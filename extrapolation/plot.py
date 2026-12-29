"""Draw the README figure from the saved R results using Matplotlib."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
INK, SLATE, RULE = "#142B3E", "#465D70", "#DCE4EA"
TEAL, RUST = "#007C76", "#C34E23"


def plot():
    with (HERE / "results/by_seed.csv").open(encoding="utf-8") as f:
        data = list(csv.DictReader(f))

    fig, axes = plt.subplots(1, 2, figsize=(12, 6.45), sharex=True, sharey=True)
    fig.subplots_adjust(left=.072, right=.968, bottom=.14, top=.706, wspace=.16)
    fig.text(.035, .919, "The validation split changes which curve wins",
             color=INK, size=22, weight="bold")
    fig.text(.035, .86, "Boston   /   506 observations   /   20 repeats of 10-fold CV",
             size=12, color=SLATE)
    fig.legend(handles=[
        plt.Line2D([], [], color=TEAL, marker="o", lw=0, markersize=8, label="Cubic polynomial"),
        plt.Line2D([], [], color=RUST, marker="D", lw=0, markersize=7, label="B-spline (df = 5)"),
    ], loc="center right", bbox_to_anchor=(.974, .868), frameon=False, ncol=2,
        handletextpad=.2, columnspacing=1.2, labelcolor=INK, fontsize=12)
    for ax, (key, title) in zip(axes, [
        ("row", "Random rows"), ("covariates", "Grouped by 3 attributes")
    ]):
        rows = [r for r in data if r["split"] == key]
        seeds = [int(r["seed"]) for r in rows]
        poly = [1000 * float(r["mse_poly3"]) for r in rows]
        spline = [1000 * float(r["mse_bs5"]) for r in rows]
        wins = sum(s < p for s, p in zip(spline, poly))
        ax.text(0, 1.06, title, transform=ax.transAxes, weight="bold", size=14, color=INK)
        ax.text(1, 1.06, f"Spline wins {wins}/{len(rows)}", transform=ax.transAxes,
                ha="right", size=12, color=RUST, weight="bold")
        ax.set(xlim=(3.35, 10.25), ylim=(20.75, .25), xticks=range(4, 11),
               yticks=[1, 5, 10, 15, 20])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=7, colors=SLATE, labelsize=11, labelleft=True)
        ax.grid(axis="x", color=RULE, lw=.85)
        ax.set_axisbelow(True)
        ax.hlines(seeds, poly, spline, color="#96ACBA", lw=1.5, zorder=2)
        ax.scatter(poly, seeds, c=TEAL, s=46, lw=0, zorder=3)
        ax.scatter(spline, seeds, c=RUST, s=36, lw=0, marker="D", zorder=3)
    fig.text(.5, .032, "Mean squared error  ×  1,000     ·     Lower is better     ·     Each line pairs models on one split",
             ha="center", color=SLATE, fontsize=11.5)
    fig.savefig(HERE / "split-comparison.png", facecolor="white", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot()
