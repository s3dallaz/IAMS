"""
Test 4 - Ablation study: replay the recorded trials offline with one
protection switched off at a time.

Input: evaluation/trials/trial_NNN.npz (frames + timestamps + challenge seed),
recorded by evaluation/liveness_trial.py.

Every clip is fed frame by frame, at its recorded timestamps, through a fresh
RealTimeAttendanceManager (the app's own class) on the evaluation database
copy. A simulated clock replaces time.time()/monotonic() in the pipeline so
timers (challenge time limit, recheck, face-lost grace) run on the recording's
own time, and the liveness challenge is seeded with the trial's seed, so the
same challenge as in the live trial is asked. As in the vision engine,
liveness is updated on every frame and recognition / spoof checks / marking
run at most every config.RECOGNITION_INTERVAL seconds.

Configurations:
  full                 everything on (should repeat the live result)
  no_blink_headturn    blink + head-turn challenge off (1 blink -> 0, no turn)
  no_minifasnet        MiniFASNet anti-spoof models off
  no_screen_detector   phone / laptop / TV detector off
  no_margin            ambiguity margin 0 (recognition)
  no_spoof_checks      MiniFASNet AND screen detector off (challenge still on)
  recognition_only     all liveness and spoof checks off

    .venv\\Scripts\\python.exe -m evaluation.ablation_replay
    .venv\\Scripts\\python.exe -m evaluation.ablation_replay --trials-dir some/folder
"""

import argparse
import csv
import json
import os
import random
import sys
import time as real_time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DATABASE_NAME", "eval_liveness.db")
os.environ["ATTENDANCE_SNAPSHOTS_ENABLED"] = "false"
os.environ["SPOOF_DIAGNOSTICS"] = "false"

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402
import src.computer_vision.liveness_detector as liveness_module  # noqa: E402
import src.services.real_time_attendance_service as rtas  # noqa: E402
from src.computer_vision.face_detector import FaceDetector  # noqa: E402
from src.computer_vision.face_embedder import FaceEmbedder  # noqa: E402
from src.computer_vision.face_recognizer import FaceGallery, FaceRecognizer  # noqa: E402
from src.computer_vision.spoof_detection import AntiSpoofDetector, ScreenDetector  # noqa: E402
from src.services.enrollment_service import EnrollmentService  # noqa: E402
from src.services.session_service import SessionService, SessionStatus  # noqa: E402

OUT = ROOT / "evaluation" / "results"
CONFIGS = ["full", "no_blink_headturn", "no_minifasnet", "no_screen_detector", "no_margin",
           "no_spoof_checks", "recognition_only"]
DEFAULTS = {k: getattr(config, k) for k in ("ANTI_SPOOF_ENABLED", "SCREEN_DETECTION_ENABLED",
                                            "LIVENESS_MIN_BLINKS", "LIVENESS_MAX_BLINKS")}


class Clock:
    """Stands in for the time module inside the pipeline modules."""

    def __init__(self):
        self.now = 0.0

    def time(self):
        return self.now

    def monotonic(self):
        return self.now

    def perf_counter(self):
        return real_time.perf_counter()

    def sleep(self, s):
        real_time.sleep(s)

    def __getattr__(self, name):
        return getattr(real_time, name)


CLOCK = Clock()
rtas.time = CLOCK
liveness_module.time = CLOCK


def apply_config(name):
    for k, v in DEFAULTS.items():
        setattr(config, k, v)
    if name in ("no_minifasnet", "no_spoof_checks"):
        config.ANTI_SPOOF_ENABLED = False
    if name in ("no_screen_detector", "no_spoof_checks"):
        config.SCREEN_DETECTION_ENABLED = False
    if name == "no_blink_headturn":
        config.LIVENESS_MIN_BLINKS = 0
        config.LIVENESS_MAX_BLINKS = 0


class Shared:
    """Models loaded once and handed to every manager (they keep no per-person state)."""

    def __init__(self):
        self.detector = FaceDetector()
        self.embedder = FaceEmbedder()
        self.anti = AntiSpoofDetector()
        self.screen = ScreenDetector()
        self.gallery = FaceGallery(EnrollmentService().load_active_gallery())


def replay(clip, cfg, shared, sessions):
    apply_config(cfg)
    ts, frames, seed = clip["ts"], clip["frames"], int(clip["seed"])
    CLOCK.now = float(ts[0])
    sid = sessions.create_session(f"EVALUATION ONLY - ablation {cfg}",
                                  datetime.fromtimestamp(float(ts[0])).strftime("%Y-%m-%d %H:%M:%S"),
                                  late_threshold_minutes=60, status=SessionStatus.ACTIVE)
    margin = 0.0 if cfg == "no_margin" else config.SFACE_RECOGNITION_MARGIN
    manager = rtas.RealTimeAttendanceManager(
        session_id=sid, marked_by="evaluation_replay", face_detector=shared.detector,
        face_embedder=shared.embedder, face_recognizer=FaceRecognizer(margin=margin),
        anti_spoof_detector=shared.anti, screen_detector=shared.screen,
        require_liveness=(cfg != "recognition_only"))
    manager.set_gallery(shared.gallery)
    manager.fast_liveness = True
    manager.require_head_turn = False if cfg == "no_blink_headturn" else config.LIVENESS_REQUIRE_CHALLENGE
    random.seed(seed)
    last_proc, out = -1e9, {"marked": False, "t_marked_s": None, "identity": "", "screen": "", "flag": False,
                            "frames_processed": 0}
    proc_ms = []
    for t, jpg in zip(ts, frames):
        CLOCK.now = float(t)
        frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        manager.update_liveness(frame)
        if CLOCK.now - last_proc < config.RECOGNITION_INTERVAL:
            continue
        last_proc = CLOCK.now
        t0 = real_time.perf_counter()
        result = manager.process_frame(frame, session_id=sid)
        proc_ms.append(1000 * (real_time.perf_counter() - t0))
        out["frames_processed"] += 1
        out["screen"] = out["screen"] or manager._screen_label
        out["flag"] = out["flag"] or manager._spoof_flagged
        for f in result.processed_faces:
            if f.attendance_marked and not out["marked"]:
                out.update(marked=True, t_marked_s=round(float(t - ts[0]), 2), identity=f.identity)
        if out["marked"]:
            break
    out["process_frame_ms_mean"] = round(float(np.mean(proc_ms)), 1) if proc_ms else None
    if manager.liveness_detector is not None:
        manager.liveness_detector.close()
    apply_config("full")
    return out


def main(trials_dir):
    OUT.mkdir(parents=True, exist_ok=True)
    clips = sorted(Path(trials_dir).glob("trial_*.npz"))
    if not clips:
        print(f"No recorded trials in {trials_dir}. Run evaluation/liveness_trial.py first.")
        return 1
    live = {}
    if (Path(trials_dir) / "trials.csv").exists():
        with open(Path(trials_dir) / "trials.csv", encoding="utf-8") as f:
            live = {int(r["trial"]): r for r in csv.DictReader(f)}
    shared, sessions = Shared(), SessionService()
    rows = []
    for path in clips:
        n = int(path.stem.split("_")[1])
        clip = np.load(path, allow_pickle=True)
        kind = str(clip["kind"])
        for cfg in CONFIGS:
            r = replay(clip, cfg, shared, sessions)
            row = {"trial": n, "kind": kind, "config": cfg, **r,
                   "live_marked": live.get(n, {}).get("marked", "")}
            rows.append(row)
            print(row)
    with open(OUT / "ablation_replay.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    # Summary: attacks accepted and genuine accepted per configuration
    summary = {}
    for cfg in CONFIGS:
        rs = [r for r in rows if r["config"] == cfg]
        att = [r for r in rs if r["kind"] not in ("genuine",)]
        gen = [r for r in rs if r["kind"] == "genuine"]
        times = [r["t_marked_s"] for r in gen if r["marked"]]
        summary[cfg] = {"attacks": len(att), "attacks_marked": sum(r["marked"] for r in att),
                        "genuine": len(gen), "genuine_marked": sum(r["marked"] for r in gen),
                        "genuine_mean_time_to_mark_s": round(float(np.mean(times)), 2) if times else None,
                        "attacks_marked_by_kind": {k: sum(r["marked"] for r in att if r["kind"] == k)
                                                   for k in sorted({r["kind"] for r in att})}}
    full = [r for r in rows if r["config"] == "full" and r["live_marked"] != ""]
    agree = sum((str(r["marked"]) == r["live_marked"]) for r in full)
    summary["replay_vs_live_agreement"] = {"agree": agree, "compared": len(full)}
    (OUT / "ablation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials-dir", default=str(ROOT / "evaluation" / "trials"))
    raise SystemExit(main(ap.parse_args().trials_dir))
