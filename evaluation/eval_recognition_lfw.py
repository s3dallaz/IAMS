"""
Tests 1 and 2 - Recognition accuracy (FAR / FRR) and the ambiguity margin.

Data: the LFW (Labeled Faces in the Wild) photos that were bulk-imported on
2026-10-20 (one LFW person = one student). Their SFace encodings are read
from the gallery cache (data/face_encodings/gallery_cache_sface.npz) and the
database (read-only). Only samples from the 2026-10-20 import are used, and
exact duplicates (the same photo imported twice) are removed, so every
photo appears once.

Protocol (open-set identification, like a real class):
- A "class" = CLASS_SIZE random people who have >= 2 photos.
- Each class member is enrolled with up to ENROLL_MAX photos; ONE other photo
  of the same person is held out as the genuine attempt (never an
  enrollment photo).
- Impostor attempts = one photo each of CLASS_SIZE people who are NOT in the
  class (people with one photo, or with >= 2 photos but not chosen).
- Repeated for TRIALS random classes (fixed seed).
- Decision = the app's own FaceRecognizer.recognize() (threshold 1.128,
  margin 0.1). For the threshold / margin sweep the raw best and runner-up
  distances are kept and the same rule is applied:
  accept if best <= threshold and (runner_up - best) >= margin.
- A second, harder run puts ALL people with >= 2 photos in one gallery.

    .venv\\Scripts\\python.exe -m evaluation.eval_recognition_lfw
"""

import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.computer_vision.face_embedder import FaceEmbedding  # noqa: E402
from src.computer_vision.face_recognizer import FaceGallery, FaceRecognizer  # noqa: E402

OUT = ROOT / "evaluation" / "results"
CACHE = ROOT / "data" / "face_encodings" / "gallery_cache_sface.npz"
DB = ROOT / "data" / "database" / "attendance.db"
IMPORT_DAY = "2026-10-20"
CLASS_SIZE = 50
ENROLL_MAX = 5
TRIALS = 200
SEED = 2026
THR = config.SFACE_RECOGNITION_THRESHOLD
MARGIN = config.SFACE_RECOGNITION_MARGIN


def load_lfw():
    """{student_db_id: [unique encodings]} for the LFW import day only."""
    z = np.load(CACHE)
    enc_ids, encs, valid = z["enrollment_ids"], z["encodings"], z["valid"]
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT id, student_id FROM enrollments WHERE is_active = 1 AND enrollment_method = 'bulk_upload' "
        "AND substr(enrolled_at, 1, 10) = ?", (IMPORT_DAY,)).fetchall()
    con.close()
    student_of = dict(rows)
    people, total, dupes = {}, 0, 0
    for eid, e, ok in zip(enc_ids, encs, valid):
        sid = student_of.get(int(eid))
        if sid is None or not ok:
            continue
        total += 1
        lst = people.setdefault(sid, [])
        if any(np.dot(e - x, e - x) < 1e-8 for x in lst):   # the same photo twice
            dupes += 1
            continue
        lst.append(e.astype(np.float64))
    return people, {"samples_on_import_day": total, "exact_duplicates_removed": dupes}


def run_attempts(recognizer, gallery, probes):
    """Raw best / runner-up distances and identity for every probe."""
    out = []
    for true_id, enc, kind in probes:
        r = recognizer.recognize(FaceEmbedding(enc), gallery)
        out.append((kind, true_id, r.identity, r.distance, r.second_best_distance))
    return out


def decide(best, second, thr, margin):
    return (best <= thr) & ((second - best) >= margin)


def summarise(att, thr, margin):
    kind = np.array([a[0] for a in att])
    true_id = np.array([a[1] for a in att])
    pred = np.array([a[2] for a in att])
    best = np.array([a[3] for a in att], dtype=float)
    second = np.array([a[4] for a in att], dtype=float)
    acc = decide(best, second, thr, margin)
    g, i = kind == "genuine", kind == "impostor"
    correct = g & acc & (pred == true_id)
    misid = g & acc & (pred != true_id)
    ng, ni = int(g.sum()), int(i.sum())
    fa = int((i & acc).sum())
    tr = ni - fa
    return {
        "threshold": round(thr, 4), "margin": margin, "genuine_attempts": ng, "impostor_attempts": ni,
        "genuine_correct": int(correct.sum()), "genuine_rejected": int((g & ~acc).sum()),
        "genuine_wrong_person": int(misid.sum()), "impostor_accepted": fa, "impostor_rejected": tr,
        "FAR_%": 100 * fa / ni, "FRR_%": 100 * (ng - int(correct.sum())) / ng,
        "wrong_person_%": 100 * int(misid.sum()) / ng,
        "accuracy_%": 100 * (int(correct.sum()) + tr) / (ng + ni),
    }


def build_class_trials(people, rng):
    multi = [p for p, e in people.items() if len(e) >= 2]
    attempts = []
    raw_rec = FaceRecognizer(threshold=np.inf, margin=0.0)   # raw distances, no decision
    live_rec = FaceRecognizer()                               # the app's settings (1.128 / 0.1)
    agree = total = 0
    for _ in range(TRIALS):
        cls = rng.choice(len(multi), CLASS_SIZE, replace=False)
        cls_ids = [multi[k] for k in cls]
        entries, probes = [], []
        for sid in cls_ids:
            encs = people[sid]
            order = rng.permutation(len(encs))
            probe = encs[order[0]]
            for k in order[1:1 + ENROLL_MAX]:
                entries.append((str(sid), FaceEmbedding(encs[k])))
            probes.append((str(sid), probe, "genuine"))
        others = [p for p in people if p not in set(cls_ids)]
        for k in rng.choice(len(others), CLASS_SIZE, replace=False):
            sid = others[k]
            probes.append((str(sid), people[sid][rng.integers(len(people[sid]))], "impostor"))
        gallery = FaceGallery(entries)
        att = run_attempts(raw_rec, gallery, probes)
        # Cross-check: the app's recognizer gives the same decision as the rule
        for (kind, t, pred, b, s), (_, enc, _) in zip(att, probes):
            live = live_rec.recognize(FaceEmbedding(enc), gallery)
            total += 1
            agree += (live.is_match == bool(decide(b, s, THR, MARGIN))) and (not live.is_match or live.identity == pred)
        attempts.extend(att)
    return attempts, {"recognizer_cross_check_agree": agree, "recognizer_cross_check_total": total}


def build_full_gallery(people, rng):
    multi = [p for p, e in people.items() if len(e) >= 2]
    single = [p for p, e in people.items() if len(e) == 1]
    entries, probes = [], []
    for sid in multi:
        encs = people[sid]
        order = rng.permutation(len(encs))
        probes.append((str(sid), encs[order[0]], "genuine"))
        for k in order[1:1 + ENROLL_MAX]:
            entries.append((str(sid), FaceEmbedding(encs[k])))
    for sid in single:
        probes.append((str(sid), people[sid][0], "impostor"))
    gallery = FaceGallery(entries)
    return run_attempts(FaceRecognizer(threshold=np.inf, margin=0.0), gallery, probes), len(entries), len(multi)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    people, info = load_lfw()
    counts = np.array([len(e) for e in people.values()])
    info.update({
        "people": len(people), "unique_photos": int(counts.sum()),
        "people_with_2plus_photos": int((counts >= 2).sum()), "people_with_1_photo": int((counts == 1).sum()),
        "max_photos_one_person": int(counts.max()),
        "class_size": CLASS_SIZE, "enroll_max_photos": ENROLL_MAX, "trials": TRIALS, "seed": SEED,
        "threshold": THR, "margin": MARGIN})
    print(json.dumps(info, indent=2))

    rng = np.random.default_rng(SEED)
    att, check = build_class_trials(people, rng)
    info.update(check)
    np.save(OUT / "lfw_class_attempts.npy", np.array(att, dtype=object), allow_pickle=True)
    with open(OUT / "lfw_class_attempts.csv", "w", encoding="utf-8") as f:
        f.write("kind,true_id,closest_id,best_distance,runner_up_distance\n")
        for a in att:
            f.write(f"{a[0]},{a[1]},{a[2]},{a[3]:.6f},{a[4]:.6f}\n")

    full, n_entries, n_multi = build_full_gallery(people, np.random.default_rng(SEED + 1))
    with open(OUT / "lfw_full_gallery_attempts.csv", "w", encoding="utf-8") as f:
        f.write("kind,true_id,closest_id,best_distance,runner_up_distance\n")
        for a in full:
            f.write(f"{a[0]},{a[1]},{a[2]},{a[3]:.6f},{a[4]:.6f}\n")
    info.update({"full_gallery_samples": n_entries, "full_gallery_people": n_multi})

    results = {
        "info": info,
        "class_default": summarise(att, THR, MARGIN),
        "class_no_margin": summarise(att, THR, 0.0),
        "full_default": summarise(full, THR, MARGIN),
        "full_no_margin": summarise(full, THR, 0.0),
    }
    # Threshold sweep (with and without margin) for both setups
    sweep = []
    for setup, data in (("class50", att), ("full", full)):
        for m in (0.0, MARGIN):
            for thr in np.round(np.arange(0.70, 1.41, 0.01), 2):
                s = summarise(data, float(thr), m)
                s["setup"] = setup
                sweep.append(s)
    with open(OUT / "lfw_threshold_sweep.csv", "w", encoding="utf-8") as f:
        keys = ["setup"] + [k for k in sweep[0] if k != "setup"]
        f.write(",".join(keys) + "\n")
        for s in sweep:
            f.write(",".join(f"{s[k]:.4f}" if isinstance(s[k], float) else str(s[k]) for k in keys) + "\n")
    # Equal error rate (margin on) for the class setup
    cls = [s for s in sweep if s["setup"] == "class50" and s["margin"] == MARGIN]
    eer = min(cls, key=lambda s: abs(s["FAR_%"] - s["FRR_%"]))
    results["class_eer_point"] = eer
    results["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "lfw_recognition_summary.json").write_text(json.dumps(results, indent=2))
    for k in ("class_default", "class_no_margin", "full_default", "full_no_margin", "class_eer_point"):
        print(k, json.dumps(results[k]))
    print("cross-check", check, "runtime", results["runtime_s"])


if __name__ == "__main__":
    main()
