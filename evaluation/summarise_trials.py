"""
Tables and charts for Test 3b (live trials), Test 4 (ablation) and the live
part of Test 5. Run after liveness_trial.py (and ablation_replay.py).

    .venv\\Scripts\\python.exe -m evaluation.summarise_trials
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.plot_style import BLUE, INK2, ORANGE, save, setup  # noqa: E402

TRIALS = ROOT / "evaluation" / "trials" / "trials.csv"
RES, FIG = ROOT / "evaluation" / "results", ROOT / "evaluation" / "figures"
plt = setup()


def f(v):
    return float(v) if v not in ("", None) else None


def fresh_times(n):
    """Liveness-pass time from the per-frame log of one trial, skipping the first frames.

    For a fraction of a second after SPACE the preview still shows the result of the previous
    trial (the async result of the last frame), so a trial can look "live" at 0.0 s. A new
    trial always starts with liveness not yet confirmed, so the real pass is the first "live"
    frame after the first frame that is not "live".
    """
    p = TRIALS.parent / f"trial_{int(n):03d}.csv"
    if not p.exists():
        return None, None
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    i = next((k for k, r in enumerate(rows) if r["liveness"] != "live"), len(rows))
    live = next((float(r["t"]) for r in rows[i:] if r["liveness"] == "live"), None)
    needed = next((int(r["blinks_needed"]) for r in rows[i:] if r["blinks_needed"]), None)
    return live, needed


def trials_table():
    rows = list(csv.DictReader(open(TRIALS, encoding="utf-8")))
    for r in rows:
        live, needed = fresh_times(r["trial"])
        r["t_liveness_passed_s"] = "" if live is None else str(live)
        r["blinks_needed"] = needed
    out = {}
    for kind in sorted({r["kind"] for r in rows}):
        rs = [r for r in rows if r["kind"] == kind]
        marked = [r for r in rs if r["marked"] == "True"]
        live = [f(r["t_liveness_passed_s"]) for r in rs if f(r["t_liveness_passed_s"]) is not None]
        # The student is already in view when SPACE starts the trial, so the time to be marked is
        # measured from the start of the trial (t_first_face_s is 0.0 s in every genuine trial).
        mark_t = [f(r["t_marked_s"]) for r in marked if f(r["t_marked_s"]) is not None]
        out[kind] = {
            "attempts": len(rs), "marked": len(marked),
            "marked_as": sorted({r["marked_identity"] for r in marked}),
            "blocked_by_screen_detector": sum(1 for r in rs if r["screen_block"]),
            "flagged_by_minifasnet": sum(1 for r in rs if r["minifasnet_flag"] == "True"),
            "liveness_passed": len(live),
            "mean_time_to_pass_liveness_s": round(float(np.mean(live)), 2) if live else None,
            "median_time_to_pass_liveness_s": round(float(np.median(live)), 2) if live else None,
            "mean_time_to_mark_s": round(float(np.mean(mark_t)), 2) if mark_t else None,
            "median_time_to_mark_s": round(float(np.median(mark_t)), 2) if mark_t else None,
            "min_time_to_mark_s": round(float(np.min(mark_t)), 2) if mark_t else None,
            "max_time_to_mark_s": round(float(np.max(mark_t)), 2) if mark_t else None,
            "recognised_as_enrolled": sum(1 for r in rs if r["recognised_identities"].strip()),
            "blinks_requested": dict(sorted(Counter(r["blinks_needed"] for r in rs if r["blinks_needed"]).items())),
            "ended_by_time_limit": sum(1 for r in rs if r["ended_by"] == "time limit"),
            "mean_camera_fps": round(float(np.mean([f(r["camera_fps"]) for r in rs if f(r["camera_fps"])])), 1),
            "mean_cpu_percent": round(float(np.mean([f(r["cpu_percent_mean"]) for r in rs])), 1),
            "max_ram_mb": round(float(np.max([f(r["ram_mb_max"]) for r in rs])), 1),
        }
    attacks = [k for k in out if k not in ("genuine", "unknown_live_person")]
    out["_all_attacks"] = {"attempts": sum(out[k]["attempts"] for k in attacks),
                           "marked": sum(out[k]["marked"] for k in attacks)}
    (RES / "liveness_trials_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    g = [r for r in rows if r["kind"] == "genuine" and r["marked"] == "True"]
    if g:
        times = [f(r["t_marked_s"]) for r in g]
        fig, ax = plt.subplots(figsize=(6.0, 2.8))
        ax.hist(times, bins=np.arange(0, max(times) + 1, 0.5), color=BLUE, edgecolor="white")
        ax.set_xlabel("Seconds from the start of the attempt to being marked")
        ax.set_ylabel("Genuine trials")
        save(fig, FIG / "fig_5_8_time_to_mark.png")


def ablation():
    p = RES / "ablation_summary.json"
    if not p.exists():
        print("no ablation_summary.json yet")
        return
    s = json.loads(p.read_text())
    cfgs = ["full", "no_blink_headturn", "no_minifasnet", "no_screen_detector", "no_margin",
            "no_spoof_checks", "recognition_only"]
    labels = ["Full system", "No blink /\nhead turn", "No\nMiniFASNet", "No phone /\nscreen detector",
              "No ambiguity\nmargin", "No MiniFASNet\nand no detector", "Recognition\nonly"]
    att = [100 * s[c]["attacks_marked"] / max(1, s[c]["attacks"]) for c in cfgs]
    gen = [100 * s[c]["genuine_marked"] / max(1, s[c]["genuine"]) for c in cfgs]
    x = np.arange(len(cfgs))
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    b1 = ax.bar(x - 0.2, att, 0.38, color=ORANGE, label="Attacks that got marked (%)", edgecolor="white")
    b2 = ax.bar(x + 0.2, gen, 0.38, color=BLUE, label="Genuine attempts marked (%)", edgecolor="white")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}",
                    ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Percent of replayed clips")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8.5)
    save(fig, FIG / "fig_5_6_ablation.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    if TRIALS.exists():
        trials_table()
    else:
        print("no trials yet")
    ablation()
