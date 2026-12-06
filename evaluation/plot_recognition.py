"""Charts for tests 1-2 from evaluation/results (run eval_recognition_lfw first)."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.plot_style import BLUE, INK2, MUTED, ORANGE, save, setup  # noqa: E402

RES, FIG = ROOT / "evaluation" / "results", ROOT / "evaluation" / "figures"
THR, MARGIN = 1.128, 0.1
plt = setup()


def load_attempts(name):
    with open(RES / name, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    kind = np.array([r["kind"] for r in rows])
    best = np.array([float(r["best_distance"]) for r in rows])
    return kind, best


def load_sweep():
    with open(RES / "lfw_threshold_sweep.csv", encoding="utf-8") as f:
        return [{k: (v if k == "setup" else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]


def histogram():
    kind, best = load_attempts("lfw_class_attempts.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bins = np.arange(0.2, 1.62, 0.02)
    ax.hist(best[kind == "genuine"], bins=bins, color=BLUE, alpha=0.85, label="Genuine (enrolled student)",
            edgecolor="white", linewidth=0.4)
    ax.hist(best[kind == "impostor"], bins=bins, color=ORANGE, alpha=0.75, label="Impostor (not enrolled)",
            edgecolor="white", linewidth=0.4)
    ax.axvline(THR, color=INK2, linestyle="--", linewidth=1.2)
    ax.text(THR + 0.01, ax.get_ylim()[1] * 0.92, "threshold 1.128", color=INK2, fontsize=9)
    ax.set_xlabel("Distance to the closest enrolled face (lower = more similar)")
    ax.set_ylabel("Number of attempts")
    ax.legend(loc="upper left")
    save(fig, FIG / "fig_5_1_distance_histogram.png")


def far_frr():
    sweep = [s for s in load_sweep() if s["setup"] == "class50"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for m, style in ((MARGIN, "-"), (0.0, ":")):
        rows = [s for s in sweep if abs(s["margin"] - m) < 1e-9]
        t = [s["threshold"] for s in rows]
        lab = "with margin 0.1" if m else "no margin"
        ax.plot(t, [s["FAR_%"] for s in rows], style, color=ORANGE, label=f"FAR, {lab}")
        ax.plot(t, [s["FRR_%"] for s in rows], style, color=BLUE, label=f"FRR, {lab}")
    ax.axvline(THR, color=INK2, linestyle="--", linewidth=1.2)
    ax.text(THR - 0.008, 30, "1.128", color=INK2, fontsize=9, ha="right")
    ax.set_xlim(0.8, 1.4)
    ax.set_ylim(0, 50)
    ax.set_xlabel("Recognition threshold (distance)")
    ax.set_ylabel("Error rate (%)")
    ax.legend(loc="center right", fontsize=9, bbox_to_anchor=(1.0, 0.55))
    save(fig, FIG / "fig_5_3_far_frr_threshold.png")


def det():
    sweep = load_sweep()
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    for setup_name, color, label in (("class50", BLUE, "Class of 50 students"),
                                     ("full", ORANGE, "All 1,409 people in one gallery")):
        for m, style in ((MARGIN, "-"), (0.0, ":")):
            rows = [s for s in sweep if s["setup"] == setup_name and abs(s["margin"] - m) < 1e-9]
            far = np.clip([s["FAR_%"] for s in rows], 0.01, 100)
            frr = np.clip([s["FRR_%"] for s in rows], 0.01, 100)
            ax.plot(far, frr, style, color=color, label=f"{label}{'' if m else ' (no margin)'}")
            op = min(rows, key=lambda s: abs(s["threshold"] - 1.13))
            if m:
                ax.plot(max(op["FAR_%"], 0.01), max(op["FRR_%"], 0.01), "o", color=color, markersize=8,
                        markeredgecolor="white", markeredgewidth=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.05, 100)
    ax.set_ylim(0.01, 100)
    ax.set_xlabel("False acceptance rate, FAR (%)")
    ax.set_ylabel("False rejection rate, FRR (%)")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.text(0.06, 0.013, "dots = threshold 1.128 with margin 0.1", color=MUTED, fontsize=8)
    save(fig, FIG / "fig_5_4_det_curve.png")


def confusion():
    s = json.loads((RES / "lfw_recognition_summary.json").read_text())["class_default"]
    m = np.array([[s["genuine_correct"], s["genuine_wrong_person"], s["genuine_rejected"]],
                  [0, s["impostor_accepted"], s["impostor_rejected"]]])
    fig, ax = plt.subplots(figsize=(5.6, 2.4))
    ax.grid(False)
    shade = np.log10(m + 1) / np.log10(m.max() + 1)
    ax.imshow(shade, cmap="Blues", vmin=0, vmax=1.3, aspect="auto")
    cols = ["Marked as the\ncorrect student", "Marked as a\ndifferent student", "Rejected\n(Unknown)"]
    rows = ["Genuine attempt\n(10,000)", "Impostor attempt\n(10,000)"]
    ax.set_xticks(range(3), cols)
    ax.set_yticks(range(2), rows)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i in range(2):
        for j in range(3):
            txt = "n/a" if (i == 1 and j == 0) else f"{m[i, j]:,}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=11,
                    color="white" if shade[i, j] > 0.8 else "#0b0b0b")
    ax.xaxis.tick_top()
    save(fig, FIG / "fig_5_2_confusion_matrix.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    histogram()
    far_frr()
    det()
    confusion()
