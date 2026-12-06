"""Charts for the multi-face benchmark and the spoof-log analysis."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.plot_style import AQUA, BLUE, INK2, MUTED, ORANGE, save, setup  # noqa: E402

RES, FIG = ROOT / "evaluation" / "results", ROOT / "evaluation" / "figures"
plt = setup()


def multiface():
    app = json.loads((RES / "multiface_summary.json").read_text())["by_n"]
    big = json.loads((RES / "multiface_summary_topk5000.json").read_text())["by_n"]
    n = [r["faces_in_frame"] for r in app]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.2))
    for data, color, label in ((app, ORANGE, "App setting (top_k = 50)"), (big, BLUE, "top_k = 5000")):
        a1.plot(n, [100 * r["detected"] / r["faces_total"] for r in data], "-o", color=color, label=label,
                markersize=5, markeredgecolor="white")
        a2.plot(n, [r["total_ms"] for r in data], "-o", color=color, label=label, markersize=5,
                markeredgecolor="white")
    a1.set_ylim(0, 105)
    a1.set_xlabel("Faces in the frame")
    a1.set_ylabel("Faces detected (%)")
    a1.set_title("(a) Faces found", loc="left", color=INK2)
    a2.axhline(2000, color=MUTED, linestyle="--", linewidth=1)
    a2.text(1, 1880, "2 s requirement", color=MUTED, fontsize=8.5, va="top")
    a2.set_ylim(0, 2100)
    a2.set_xlabel("Faces in the frame")
    a2.set_ylabel("Processing time per frame (ms)")
    a2.set_title("(b) Time for all faces", loc="left", color=INK2)
    a1.legend(loc="lower left", fontsize=8.5)
    save(fig, FIG / "fig_5_7_multiface.png")


def spoof_log():
    s = json.loads((RES / "spoof_log_summary.json").read_text())
    types = ["phone detected", "TV / laptop screen detected", "photo/screen frames (MiniFASNet)"]
    labels = ["Phone detected", "TV / laptop\ndetected", "Photo/screen frames\n(MiniFASNet)"]
    tx = s["type_x_identity"]
    enrolled = [tx[t]["enrolled student"] for t in types]
    unknown = [tx[t]["Unknown"] for t in types]
    notlog = [tx[t]["not logged"] for t in types]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    y = range(len(types))
    ax.barh(y, enrolled, color=BLUE, label="Face matched an enrolled student", height=0.55,
            edgecolor="white", linewidth=2)
    ax.barh(y, unknown, left=enrolled, color=ORANGE, label="Face was Unknown", height=0.55,
            edgecolor="white", linewidth=2)
    left2 = [a + b for a, b in zip(enrolled, unknown)]
    ax.barh(y, notlog, left=left2, color=AQUA, label="Identity not logged", height=0.55,
            edgecolor="white", linewidth=2)
    for i, t in enumerate(types):
        ax.text(left2[i] + notlog[i] + 0.6, i, str(s["by_type"][t]), va="center", color=INK2, fontsize=9)
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Blocked attempts in the log (18 Oct - 5 Nov)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper right", fontsize=8.5)
    save(fig, FIG / "fig_5_5_spoof_log.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    multiface()
    spoof_log()
