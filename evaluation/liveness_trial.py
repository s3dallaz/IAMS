"""
Test 3b - Labelled liveness / anti-spoofing trials at the camera (run by hand).

Runs the app's own real-time pipeline (src.realtime.engine.VisionEngine: same
camera setup, liveness challenge, MiniFASNet, phone/screen detector,
recognition and attendance service) against a COPY of the database
(data/database/eval_liveness.db), so the real attendance data is never touched.

For every trial it saves, in evaluation/trials/:
- trial_NNN.npz  : every camera frame (JPEG, quality 95) + its timestamp, for
                   the offline ablation replay (evaluation/ablation_replay.py)
- trial_NNN.csv  : what the pipeline said on every processed frame
- trials.csv     : one summary row per trial (type, seed, result, times)

The random liveness challenge is seeded per trial (seed saved), so the replay
can ask for the same challenge.

Keys in the video window:
  1 genuine (enrolled person, live)   2 printed photo        3 phone photo
  4 phone video replay                5 laptop video replay  6 unknown live person
  SPACE  start the chosen trial          E  end the trial now
  Q      quit (closes the camera)

A trial ends by itself 1 s after a mark, or after TRIAL_SECONDS.

    .venv\\Scripts\\python.exe -m evaluation.liveness_trial --who "Abdelrahman"
    .venv\\Scripts\\python.exe -m evaluation.liveness_trial --perf 120   (performance run, no recording)
"""

import argparse
import csv
import os
import random
import shutil
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EVAL_DB_NAME = "eval_liveness.db"
# Must be set before config is imported
os.environ["DATABASE_NAME"] = EVAL_DB_NAME
os.environ["ATTENDANCE_SNAPSHOTS_ENABLED"] = "false"

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import psutil  # noqa: E402

import config  # noqa: E402
from src.realtime.engine import VisionEngine, draw_preview, instruction_bar  # noqa: E402
from src.services.session_service import SessionService, SessionStatus  # noqa: E402
from src.utils.performance_timer import get_timer  # noqa: E402

TRIALS_DIR = ROOT / "evaluation" / "trials"
TRIAL_SECONDS = 30.0
KINDS = {ord("1"): "genuine", ord("2"): "printed_photo", ord("3"): "phone_photo",
         ord("4"): "phone_video", ord("5"): "laptop_video", ord("6"): "unknown_live_person"}
SUMMARY_FIELDS = ["trial", "kind", "who", "seed", "started_at", "session_id", "duration_s", "frames",
                  "camera_fps", "t_first_face_s", "t_first_recognised_s", "t_liveness_passed_s", "t_marked_s",
                  "marked", "marked_identity", "recognised_identities", "screen_block", "minifasnet_flag",
                  "recheck_passed", "last_reason", "cpu_percent_mean", "ram_mb_max", "ended_by"]


def copy_database():
    src, dst = config.DATABASE_DIR / "attendance.db", config.DATABASE_DIR / EVAL_DB_NAME
    if dst.exists():
        return dst
    print(f"Copying the database to {dst.name} (the real database is not changed)...")
    with sqlite3.connect(f"file:{src}?mode=ro", uri=True) as s, sqlite3.connect(dst) as d:
        s.backup(d)
    return dst


def next_trial_number():
    TRIALS_DIR.mkdir(parents=True, exist_ok=True)
    done = [int(p.stem.split("_")[1]) for p in TRIALS_DIR.glob("trial_*.npz")]
    return max(done, default=0) + 1


def new_session(sessions, n, kind):
    return sessions.create_session(f"EVALUATION ONLY - liveness trial {n} ({kind})",
                                   datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                   late_threshold_minutes=60, status=SessionStatus.ACTIVE)


def face_row(t0, now, result):
    f = result.processed_faces[0] if len(result.processed_faces) == 1 else None
    return {
        "t": round(now - t0, 3), "faces": result.faces_detected, "multiple": result.multiple_faces,
        "identity": f.identity if f else "", "recognised": f.is_recognized if f else "",
        "distance": round(f.recognition_distance, 4) if f and f.recognition_distance != float("inf") else "",
        "liveness": f.liveness_state.value if f else "", "blinks": f.blink_count if f else "",
        "blinks_needed": f.min_blinks_required if f else "", "challenge": f.challenge_type if f else "",
        "challenge_state": f.challenge_state if f else "",
        "spoof_score": round(f.spoof_score, 3) if f and f.spoof_score is not None else "",
        "marked": f.attendance_marked if f else False, "reason": (f.reason if f else result.message)[:120],
    }


def run(args):
    copy_database()
    sessions = SessionService()
    proc = psutil.Process()
    holder = {"sid": new_session(sessions, 0, "warm-up")}
    engine = VisionEngine(session_id=holder["sid"], settings={})
    if not engine.start():
        print("Could not start:", engine.status().get("error"))
        return 1
    manager = engine.manager
    print("Loading the student gallery...")
    engine._gallery_ready.wait(120)
    win = "IAMS evaluation - liveness trials"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    kind, trial = "genuine", None
    perf = {"start": time.time(), "frames": 0, "cpu": [], "ram": [], "last_sample": 0.0}
    proc.cpu_percent(None)
    try:
        while not engine.stopped:
            ok, frame = engine.camera.read_frame()
            if not ok or frame is None:
                continue
            now = time.time()
            manager.update_liveness(frame)
            result = manager.process_frame_async(frame, session_id=engine.session_id)
            manager.refresh_liveness_display(result)
            engine._remember_mark(result, now)
            text, color = instruction_bar(result, engine._last_mark, now, None)
            view = draw_preview(frame, text, color)
            if now - perf["last_sample"] >= 1.0:
                perf["last_sample"] = now
                perf["cpu"].append(proc.cpu_percent(None))
                perf["ram"].append(proc.memory_info().rss / 2 ** 20)
            perf["frames"] += 1

            if args.perf:
                el = now - perf["start"]
                cv2.putText(view, f"PERFORMANCE RUN {el:5.0f}/{args.perf} s", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                if el >= args.perf:
                    break
            elif trial is None:
                cv2.putText(view, f"Next: {kind}  (keys 1-6 choose, SPACE start, Q quit)", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            else:
                el = now - trial["t0"]
                ok_j, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                trial["frames"].append(jpg.tobytes())
                trial["ts"].append(now)
                row = face_row(trial["t0"], now, result)
                if row != trial.get("last_row_key"):
                    trial["rows"].append(row)
                    trial["last_row_key"] = row
                f = result.processed_faces[0] if len(result.processed_faces) == 1 else None
                if result.faces_detected and trial["t_face"] is None:
                    trial["t_face"] = el
                if f and f.is_recognized:
                    trial["ids"].add(f.identity)
                    if trial["t_rec"] is None:
                        trial["t_rec"] = el
                if f and f.liveness_state.value == "live" and trial["t_live"] is None:
                    trial["t_live"] = el
                if manager._screen_label:
                    trial["screen"] = manager._screen_label
                if manager._spoof_flagged:
                    trial["flag"] = True
                trial["recheck"] = max(trial["recheck"], manager._spoof_rechecks_passed)
                if f:
                    trial["reason"] = f.reason
                if f and f.attendance_marked and trial["t_mark"] is None:
                    trial["t_mark"], trial["mark_id"] = el, f.identity
                cv2.putText(view, f"TRIAL {trial['n']} {trial['kind']}  {el:4.1f}s  (E = end)", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                if trial["t_mark"] is not None and el - trial["t_mark"] >= 1.0:
                    finish(trial, "marked", perf, proc)
                    trial = None
                elif el >= TRIAL_SECONDS:
                    finish(trial, "time limit", perf, proc)
                    trial = None
            cv2.imshow(win, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                if trial:
                    finish(trial, "quit", perf, proc)
                break
            if trial is None and key in KINDS:
                kind = KINDS[key]
            elif trial is None and key == ord(" ") and not args.perf:
                n = next_trial_number()
                sid = new_session(sessions, n, kind)
                engine.session_id = sid
                manager.set_session(sid)
                manager.reset_tracking()
                engine._last_mark = None
                seed = random.SystemRandom().randrange(1, 10 ** 9)
                random.seed(seed)
                trial = {"n": n, "kind": kind, "who": args.who if kind == "genuine" else args.attacker, "seed": seed,
                         "sid": sid, "t0": time.time(), "started": datetime.now().isoformat(timespec="seconds"),
                         "frames": [], "ts": [], "rows": [], "ids": set(), "t_face": None, "t_rec": None,
                         "t_live": None, "t_mark": None, "mark_id": "", "screen": "", "flag": False,
                         "recheck": 0, "reason": "", "cpu0": len(perf["cpu"]), "ram0": len(perf["ram"])}
                print(f"Trial {n} started: {kind} (seed {seed})")
            elif trial is not None and key in (ord("e"), ord("E")):
                finish(trial, "ended by hand", perf, proc)
                trial = None
    finally:
        engine.shutdown()          # releases the camera
        cv2.destroyAllWindows()
    if args.perf:
        save_perf(perf)
    return 0


def finish(trial, ended_by, perf, proc):
    n = trial["n"]
    ts = np.array(trial["ts"])
    np.savez(TRIALS_DIR / f"trial_{n:03d}.npz", ts=ts,
             frames=np.array(trial["frames"], dtype=object), seed=trial["seed"], kind=trial["kind"])
    if trial["rows"]:
        with open(TRIALS_DIR / f"trial_{n:03d}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(trial["rows"][0].keys()))
            w.writeheader()
            w.writerows(trial["rows"])
    cpu = perf["cpu"][trial["cpu0"]:] or [float("nan")]
    ram = perf["ram"][trial["ram0"]:] or [float("nan")]
    dur = float(ts[-1] - ts[0]) if len(ts) > 1 else 0.0
    rnd = lambda v: "" if v is None else round(v, 2)  # noqa: E731
    row = {"trial": n, "kind": trial["kind"], "who": trial["who"], "seed": trial["seed"],
           "started_at": trial["started"], "session_id": trial["sid"], "duration_s": round(dur, 2),
           "frames": len(ts), "camera_fps": round((len(ts) - 1) / dur, 1) if dur else "",
           "t_first_face_s": rnd(trial["t_face"]), "t_first_recognised_s": rnd(trial["t_rec"]),
           "t_liveness_passed_s": rnd(trial["t_live"]), "t_marked_s": rnd(trial["t_mark"]),
           "marked": trial["t_mark"] is not None, "marked_identity": trial["mark_id"],
           "recognised_identities": " ".join(sorted(trial["ids"])), "screen_block": trial["screen"],
           "minifasnet_flag": trial["flag"], "recheck_passed": trial["recheck"],
           "last_reason": trial["reason"][:120], "cpu_percent_mean": round(float(np.mean(cpu)), 1),
           "ram_mb_max": round(float(np.max(ram)), 1), "ended_by": ended_by}
    path = TRIALS_DIR / "trials.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"Trial {n} ({trial['kind']}): {'MARKED as ' + trial['mark_id'] if row['marked'] else 'not marked'}"
          f" - {ended_by}; {len(ts)} frames")


def save_perf(perf):
    out = ROOT / "evaluation" / "results"
    out.mkdir(parents=True, exist_ok=True)
    stats = {name: {"count": st.count, "avg_ms": round(st.avg_ms, 2), "min_ms": round(st.min_ms, 2),
                    "max_ms": round(st.max_ms, 2)}
             for name, st in get_timer().get_stats().items()}
    dur = time.time() - perf["start"]
    res = {"duration_s": round(dur, 1), "frames": perf["frames"], "preview_fps": round(perf["frames"] / dur, 1),
           "cpu_percent_mean": round(float(np.mean(perf["cpu"][1:])), 1),
           "cpu_percent_max": round(float(np.max(perf["cpu"][1:])), 1),
           "cpu_logical_cores": psutil.cpu_count(),
           "ram_mb_mean": round(float(np.mean(perf["ram"])), 1), "ram_mb_max": round(float(np.max(perf["ram"])), 1),
           "cpu_samples": perf["cpu"], "ram_samples": [round(r, 1) for r in perf["ram"]],
           "timers": stats, "machine": "desktop i5-12400F", "run_at": datetime.now().isoformat(timespec="seconds")}
    import json
    (out / "live_performance.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({k: v for k, v in res.items() if not k.endswith("samples")}, indent=2, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--who", default="participant", help="Name of the enrolled person doing genuine trials")
    ap.add_argument("--attacker", default="attacker", help="Who holds the photo / phone in attack trials")
    ap.add_argument("--perf", type=int, default=0, help="Performance run of this many seconds (no trials)")
    raise SystemExit(run(ap.parse_args()))
