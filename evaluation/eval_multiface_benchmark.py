"""
Test 5 (part) - Several faces in one frame, 1 to 50.

Builds 1280x720 frames (the camera size IAMS uses) holding N different LFW
faces in a grid, then times the app's own components on each frame:
- YuNet face detection of the whole frame (FaceDetector.detect_faces)
- SFace alignment + encoding of every detected face (FaceEmbedder)
- matching every encoding against a class gallery (FaceRecognizer)
- MiniFASNet anti-spoof score of every face (AntiSpoofDetector)
- the phone / screen detector on the frame (ScreenDetector)
and checks how many of the N faces were found and recognised as the right
person. The gallery holds up to 5 OTHER photos of each person (the pasted photo
is never in the gallery), plus 50 - N extra people so it is always a class of
about 50.

Note: the live system marks one student at a time (the face in front); this
test measures what the vision components can handle when many faces are in
view, which is the cost of a crowded frame.

    .venv\\Scripts\\python.exe -m evaluation.eval_multiface_benchmark
"""

import json
import sqlite3
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.computer_vision.face_detector import FaceDetector  # noqa: E402
from src.computer_vision.face_embedder import FaceEmbedder, FaceEmbedding  # noqa: E402
from src.computer_vision.face_recognizer import FaceGallery, FaceRecognizer  # noqa: E402
from src.computer_vision.spoof_detection import AntiSpoofDetector, ScreenDetector  # noqa: E402

OUT = ROOT / "evaluation" / "results"
CACHE = ROOT / "data" / "face_encodings" / "gallery_cache_sface.npz"
DB = ROOT / "data" / "database" / "attendance.db"
IMG_DIR = ROOT / "data" / "enrollment_images"
W, H = 1280, 720
NS = [1, 2, 5, 10, 20, 30, 40, 50]
FRAMES_PER_N = 5
REPEATS = 5
SEED = 7


def lfw_people():
    """{student_code: [(image_path, encoding)]} for LFW people with >= 2 photos."""
    z = np.load(CACHE)
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    ok = {r[0] for r in con.execute(
        "SELECT id FROM enrollments WHERE is_active=1 AND enrollment_method='bulk_upload' "
        "AND substr(enrolled_at,1,10)='2026-10-20'")}
    con.close()
    people = {}
    for eid, path, ident, enc, valid in zip(z["enrollment_ids"], z["paths"], z["identities"], z["encodings"],
                                            z["valid"]):
        if int(eid) not in ok or not valid:
            continue
        p = Path(path)
        img = IMG_DIR / ident / p.name.replace("enc_sface_", "face_").replace(".npy", ".jpg")
        if img.exists():
            people.setdefault(ident, []).append((img, enc.astype(np.float64)))
    return {k: v for k, v in people.items() if len(v) >= 2}


def make_frame(images, rng):
    frame = np.full((H, W, 3), 128, np.uint8)
    frame = cv2.add(frame, rng.integers(0, 20, frame.shape, dtype=np.uint8))
    n = len(images)
    cols = int(np.ceil(np.sqrt(n * W / H)))
    rows = int(np.ceil(n / cols))
    cw, ch = W // cols, H // rows
    boxes = []
    for k, img in enumerate(images):
        r, c = divmod(k, cols)
        im = cv2.imread(str(img))
        face_h = im.shape[0]
        pad = int(0.3 * max(im.shape[:2]))
        im = cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        s = min(cw / im.shape[1], ch / im.shape[0], 3.0) * 0.95
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
        y0, x0 = r * ch + (ch - im.shape[0]) // 2, c * cw + (cw - im.shape[1]) // 2
        frame[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
        boxes.append((x0, y0, im.shape[1], im.shape[0], int(face_h * s)))
    return frame, boxes


def inside(face_box, cell):
    x, y, w, h = face_box
    cx, cy = x + w / 2, y + h / 2
    X, Y, Wc, Hc = cell[:4]
    return X <= cx <= X + Wc and Y <= cy <= Y + Hc


def main(top_k=None):
    """top_k=None: the app's detector unchanged. A number: the same YuNet model
    with that top_k (a what-if setting, NOT what the app uses)."""
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if top_k is None else f"_topk{top_k}"
    rng = np.random.default_rng(SEED)
    people = lfw_people()
    codes = sorted(people)
    detector = FaceDetector(backend="yunet")
    if top_k is not None:
        detector._yunet = cv2.FaceDetectorYN.create(
            str(config.YUNET_MODEL_PATH), "", (320, 320),
            score_threshold=detector.min_detection_confidence, nms_threshold=0.3, top_k=top_k)
        detector._yunet_size = (320, 320)
    embedder = FaceEmbedder(backend="sface")
    recognizer = FaceRecognizer()
    anti = AntiSpoofDetector()
    screen = ScreenDetector()
    print("anti-spoof available:", anti.available, "screen detector available:", screen.available)

    # warm-up
    f0, _ = make_frame([people[codes[0]][0][0]], rng)
    for _ in range(3):
        detector.detect_faces(f0)
        screen.detect_screens(f0) if screen.available else None

    rows = []
    for n in NS:
        for fi in range(FRAMES_PER_N):
            chosen = list(rng.choice(len(codes), 50, replace=False))
            in_frame = [codes[k] for k in chosen[:n]]
            probes, entries = [], []
            for code in [codes[k] for k in chosen]:
                photos = people[code]
                order = rng.permutation(len(photos))
                if code in in_frame:
                    probes.append(photos[order[0]][0])
                    rest = order[1:]
                else:
                    rest = order
                entries += [(code, FaceEmbedding(photos[j][1])) for j in rest[:5]]
            gallery = FaceGallery(entries)
            frame, cells = make_frame(probes, rng)
            t_det, t_emb, t_match, t_anti, t_screen = [], [], [], [], []
            for rep in range(REPEATS):
                t = time.perf_counter()
                faces = detector.detect_faces(frame)
                t_det.append(time.perf_counter() - t)
                t = time.perf_counter()
                embs = [embedder.generate_embedding_from_frame(frame, f) for f in faces]
                t_emb.append(time.perf_counter() - t)
                t = time.perf_counter()
                results = [recognizer.recognize(e, gallery) for e in embs]
                t_match.append(time.perf_counter() - t)
                if anti.available:
                    t = time.perf_counter()
                    for f in faces:
                        anti.real_score(frame, f.bbox)
                    t_anti.append(time.perf_counter() - t)
                if screen.available:
                    t = time.perf_counter()
                    screen.detect_screens(frame)
                    t_screen.append(time.perf_counter() - t)
            found, correct, wrong = 0, 0, 0
            for k, cell in enumerate(cells):
                hit = [i for i, f in enumerate(faces) if inside(f.bbox, cell)]
                if hit:
                    found += 1
                    r = results[hit[0]]
                    if r.is_match and r.identity == in_frame[k]:
                        correct += 1
                    elif r.is_match:
                        wrong += 1
            med = lambda v: 1000 * float(np.median(v)) if v else None  # noqa: E731
            row = {"faces_in_frame": n, "frame": fi, "faces_detected": found, "extra_detections": len(faces) - found,
                   "recognised_correct": correct, "recognised_wrong_person": wrong,
                   "face_px_height": int(np.median([c[4] for c in cells])),
                   "detect_ms": med(t_det), "encode_all_ms": med(t_emb), "match_all_ms": med(t_match),
                   "antispoof_all_ms": med(t_anti), "screen_ms": med(t_screen)}
            row["total_ms"] = sum(v for k, v in row.items() if k.endswith("_ms") and v is not None)
            rows.append(row)
            print(row)
            if fi == 0 and top_k is None:
                cv2.imwrite(str(OUT / f"multiface_example_{n:02d}.jpg"), frame)

    keys = list(rows[0].keys())
    with open(OUT / f"multiface_benchmark{tag}.csv", "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.2f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    summary = []
    for n in NS:
        rs = [r for r in rows if r["faces_in_frame"] == n]
        s = {"faces_in_frame": n, "frames": len(rs), "faces_total": n * len(rs),
             "detected": sum(r["faces_detected"] for r in rs),
             "recognised_correct": sum(r["recognised_correct"] for r in rs),
             "recognised_wrong_person": sum(r["recognised_wrong_person"] for r in rs),
             "face_px_height": rs[0]["face_px_height"]}
        for k in ("detect_ms", "encode_all_ms", "match_all_ms", "antispoof_all_ms", "screen_ms", "total_ms"):
            vals = [r[k] for r in rs if r[k] is not None]
            s[k] = round(float(np.mean(vals)), 1) if vals else None
        summary.append(s)
    meta = {"frame_size": [W, H], "frames_per_n": FRAMES_PER_N, "repeats_per_frame": REPEATS,
            "cpu": "Intel Core i5-12400F (desktop)", "yunet_top_k": top_k or 50, "threshold": recognizer.threshold, "margin": recognizer.margin}
    (OUT / f"multiface_summary{tag}.json").write_text(json.dumps({"meta": meta, "by_n": summary}, indent=2))
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()            # the app as it is (YuNet top_k = 50)
    main(top_k=5000)  # what-if: more detection candidates kept before NMS
