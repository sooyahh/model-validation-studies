"""Regenerate the two follow-up figures from public summary tables."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


HERE = Path(__file__).resolve().parent
INK, SLATE, RULE = "#142B3E", "#465D70", "#DCE4EA"
TEAL, RUST, SHADE = "#007C76", "#C34E23", "#EFF3F6"


def read(name):
    with (HERE / "results" / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def canvas(title, subtitle, height=6.2):
    fig = plt.figure(figsize=(12, height), facecolor="white")
    fig.text(.033, .915, title, size=21, weight="bold", color=INK)
    fig.text(.034, .852, subtitle, size=12, color=SLATE)
    return fig


def style(ax, axis):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, labelsize=11, colors=SLATE)
    ax.grid(axis=axis, color=RULE, lw=.8)
    ax.set_axisbelow(True)


def curves():
    grid, points = read("curve_grid"), read("distance_profile")
    scores = {r["fitted"]: r for r in read("knot_control")
              if r["scope"] == "all" and r["fitted"] == r["knots"]}
    fig = canvas("One training group changes the curve at short distances",
                 "Both panels predict the same 132 held-out observations. Dots show their mean distance and NOX in each bin.")
    fig.legend(handles=[
        plt.Line2D([], [], color=TEAL, lw=3, label="Cubic polynomial"),
        plt.Line2D([], [], color=RUST, lw=3, ls="--", label="B-spline (df = 5)"),
        plt.Line2D([], [], color=INK, lw=0, marker="o", markersize=8, label="Held-out means"),
        Patch(facecolor=SHADE, edgecolor=RULE, label="Below training range"),
    ], loc="center", bbox_to_anchor=(.5, .783), frameon=False, ncol=4,
        columnspacing=2, labelcolor=INK, fontsize=11.5)
    for i, (key, title) in enumerate([("with30", "With the 30-row group"),
                                      ("without30", "Without the 30-row group")]):
        ax = fig.add_axes([.078 + .47 * i, .163, .418, .462])
        style(ax, "y")
        rows = [r for r in grid if r["fitted"] == key]
        score = scores[key]
        ax.text(0, 1.145, title, transform=ax.transAxes, weight="bold", color=INK, size=14)
        ax.text(1, 1.145, f"{score['n_train']} training rows", transform=ax.transAxes,
                ha="right", color=SLATE, size=11)
        ax.text(0, 1.045, f"Cubic MSE  {float(score['poly3']):.5f}",
                transform=ax.transAxes, color=TEAL, size=11.5, weight="bold")
        ax.text(.52, 1.045, f"Spline MSE  {float(score['bs5']):.5f}",
                transform=ax.transAxes, color=RUST, size=11.5, weight="bold")
        ax.axvspan(1.1, float(rows[0]["training_min"]), color=SHADE, zorder=0)
        for model, color, ls in [("poly3", TEAL, "-"), ("bs5", RUST, "--")]:
            ax.plot([float(r["distance"]) for r in rows], [float(r[model]) for r in rows],
                    c=color, lw=2.8, ls=ls)
        ax.scatter([float(r["mean_dis"]) for r in points], [float(r["nox"]) for r in points],
                   color=INK, edgecolor="white", lw=1.2, s=75, zorder=5)
        ax.set(xlim=(1.1, 4.1), ylim=(.42, 1.065), xticks=[1.5, 2, 2.5, 3, 3.5, 4])
        if i == 0:
            ax.set_ylabel("NOX concentration", color=SLATE, fontsize=11.5)
    fig.text(.515, .05, "Weighted distance to employment centers (dis)", ha="center",
             size=11.5, color=SLATE)
    fig.savefig(HERE / "training-group.png", dpi=160)
    plt.close(fig)


def selection():
    fixed = {r["model"]: r for r in read("nested_selection")}
    rules = {r["rule"]: r for r in read("nested_summary")}
    fig = canvas("The best fixed curve depends on what gets equal weight",
                 "Each group is held out once. The same predictions are averaged by group or by row. Lower MSE is better.", 6.85)
    labels = ["Natural spline (df = 3)", "Cubic polynomial", "B-spline (df = 5)",
              "Always use the cubic", "Select by group MSE", "Select by row MSE"]
    for j, label in enumerate(labels):
        fig.text(.036, [.652, .582, .512, .346, .276, .206][j], label, va="center", color=INK, size=12)
    fig.text(.035, .72, "Fixed curves  /  selected examples", weight="bold", color=INK, size=12)
    fig.text(.035, .412, "Selection rules  /  nested validation", weight="bold", color=INK, size=12)
    for j, (unit, title) in enumerate([("group", "Equal weight per group"),
                                       ("row", "Equal weight per row")]):
        x0 = .31 + .345 * j
        fig.text(x0, .757, title, size=14, color=INK, weight="bold")
        ax = fig.add_axes([x0, .171, .316, .516])
        style(ax, "x")
        mse = f"{unit}_mse"
        vals = [float(fixed[m]["full_logo_" + mse]) for m in ("ns3", "poly3", "bs5")]
        vals += [float(rules[k][mse]) for k in ("fixed_poly3", "group_mse", "row_mse")]
        for k, value in enumerate(vals):
            best = value == min(vals[:3] if k < 3 else vals[3:])
            y = [446, 376, 306, 140, 70, 0][k]
            ax.barh(y, value * 1000, height=37, color=TEAL if best else "#B1C3CF")
            ax.text(value * 1000 + .16, y, f"{value * 1000:.3f}", va="center",
                    size=11.5, color=TEAL if best else INK, weight="bold" if best else "normal")
        ax.set(xticks=range(0, 10, 2), yticks=[], xlim=(0, 9.9), ylim=(-35, 481))
    fig.text(.035, .06, "MSE × 1,000", color=SLATE, size=11.5, weight="bold")
    fig.text(.31, .06, "Teal marks the lowest error within each comparison.", color=TEAL, size=11.5)
    fig.savefig(HERE / "selection.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    curves()
    selection()
