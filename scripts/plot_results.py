"""Charts from results/v3/summary.json.  python scripts/plot_results.py

error_rates.png is the released detector on its own (README). before_after.png adds the CNN baseline."""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "results", "v3")
SETS = [("InTheWild|clean", "In-the-Wild"), ("InTheWild|opus16", "In-the-Wild, Opus 16 kbps"),
        ("SONAR|clean", "SONAR"), ("asvspoof2019_eval|clean", "ASVspoof 2019 eval"),
        ("ASVspoof2021_LA|clean", "ASVspoof 2021 LA"), ("DFADD|clean", "DFADD"), ("CD-ADD|clean", "CD-ADD")]
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def released(s):
    cells = s["models"][s["released_model"]]["test"]
    fig, ax = plt.subplots(figsize=(8, 3.9), dpi=160)
    for i, (k, _) in enumerate(SETS):
        v = cells[k]["eer"] * 100
        ax.barh(i, v, .56, color="#257de0")
        ax.text(v + .2, i, f"{v:.1f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(range(len(SETS)), [n for _, n in SETS])
    ax.set_ylim(len(SETS) - .5, -.6)
    ax.set_xlim(0, 15)
    ax.set_xlabel("Equal error rate, % (lower is better, 50 is guessing)", color=MUTED)
    ax.tick_params(length=0, colors=MUTED)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.xaxis.grid(True, color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    fig.suptitle("Error on test sets that were not used in training", x=.02, ha="left", color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .98))
    fig.savefig(f"{ROOT}/error_rates.png")
    plt.close(fig)


def main():
    s = json.load(open(f"{ROOT}/summary.json"))
    new, old = s["models"][s["released_model"]]["test"], s["models"]["cnn_full"]["test"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    released(s)
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=160)
    h = 0.34
    for i, (k, _) in enumerate(SETS):
        for cells, dy, color, name in ((old, -h / 2 - .02, "#f47230", "Old CNN (best on ASVspoof 2019, 3 seeds)"),
                                       (new, h / 2 + .02, "#257de0", "New detector")):
            v = cells[k]["eer"] * 100
            ax.barh(i + dy, v, h, color=color, label=name if i == 0 else None)
            ax.text(v + .7, i + dy, f"{v:.1f}", va="center", color=INK, fontsize=9,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.axvline(50, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0)
    ax.text(50.6, -.62, "guessing", color=MUTED, fontsize=9, va="center")
    ax.set_yticks(range(len(SETS)), [n for _, n in SETS], color=INK)
    ax.set_ylim(len(SETS) - .45, -.85)
    ax.set_xlim(0, 60)
    ax.set_xlabel("Equal error rate, % (lower is better)", color=MUTED)
    ax.tick_params(length=0, colors=MUTED)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.xaxis.grid(True, color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    fig.suptitle("Error on test sets neither model was trained on", x=.02, ha="left", color=INK, fontsize=13)
    fig.legend(loc="upper left", bbox_to_anchor=(.01, .945), ncols=2, frameon=False, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(f"{ROOT}/before_after.png")


if __name__ == "__main__":
    main()
