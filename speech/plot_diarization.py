"""Plot speech-time errors from aggregate tables only."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


HERE = Path(__file__).resolve().parent
INK, SLATE, RULE = "#142B3E", "#465D70", "#DCE4EA"
TEAL, GREY = "#007C76", "#ACC0CD"


def read(name):
    with (HERE / "results" / f"diar_{name}.csv").open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["stratum"] == "all"]


def plot():
    scores = {(r["system"], r["rule"]): r for r in read("scores")}
    quality = {r["system"]: r for r in read("quality")}
    cases = [("threshold", "Fixed threshold"), ("relative", "Within-call ranking"),
             ("median_threshold", "Median + threshold"), ("median_relative", "Median + ranking"),
             ("first", "First speaker as dispatcher")]
    n = int(quality["neural"]["calls"])
    fig = plt.figure(figsize=(12, 6.7))
    fig.text(.032, .913, "Role errors after automatic speaker diarization",
             color=INK, weight="bold", size=21)
    fig.text(.033, .85, f"Same {n:,} full calls    /    Share of single-role speech time    /    Lower is better",
             color=SLATE, size=12)
    fig.legend(handles=[Patch(color=GREY, label="Speech missed by diarization"),
                        Patch(color=TEAL, label="Detected speech with wrong or missing role")],
               loc="center left", bbox_to_anchor=(.023, .778), ncols=2, frameon=False,
               handlelength=1.6, columnspacing=2.5, labelcolor=INK, fontsize=11.5)
    ymax = max(float(scores[system, name]["micro_pct"]) for system in quality for name, _ in cases)
    xmax = max(20, (int(ymax / 10) + 1) * 10)
    locations = [0, 1, 2.5, 3.5, 5]
    for j, (system, label) in enumerate((("neural", "Pretrained diarizer"),
                                         ("acoustic", "Acoustic clustering"))):
        ax = fig.add_axes([.261 + .362 * j, .188, .327, .463])
        ax.text(0, 1.07, label, transform=ax.transAxes, size=14, weight="bold", color=INK)
        ax.spines[:].set_visible(False)
        ax.set(yticks=[], xlim=(0, xmax * 1.165), ylim=(5.55, -.6),
               xticks=list(range(0, xmax + 1, 10 if xmax >= 40 else 5)))
        ax.tick_params(length=0, pad=7, labelsize=10.5, colors=SLATE)
        ax.xaxis.set_major_formatter("{x:.0f}%")
        ax.grid(axis="x", color=RULE, lw=.8)
        ax.set_axisbelow(True)
        missed = float(quality[system]["missed_pct"])
        for y, (rule, title) in zip(locations, cases):
            value = float(scores[system, rule]["micro_pct"])
            ax.barh(y, missed, height=.56, color=GREY)
            ax.barh(y, value - missed, height=.56, left=missed, color=TEAL)
            ax.text(value + .023 * xmax, y, f"{value:.1f}%", va="center",
                    color=INK, size=11.5, weight="bold")
            if j == 0:
                fig.text(.033, .188 + .463 * (5.55-y) / 6.15, title, size=12, va="center",
                         weight="bold" if rule == "relative" else "normal", color=INK)
    fig.text(.033, .046, "First two rows use up to 3 seconds per cluster. Median rows pool 3-second blocks. Reference overlap is excluded.",
             size=11, color=SLATE)
    fig.savefig(HERE / "diarization.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
