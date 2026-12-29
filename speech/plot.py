"""Render the matched three-second conditions without reading individual calls."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
INK, SLATE, RULE = "#142B3E", "#465D70", "#DCE4EA"
TEAL, RUST = "#007C76", "#C34E23"


def plot():
    with (HERE / "results/condition_scores.csv").open(encoding="utf-8") as f:
        rows = {r["condition"]: r for r in csv.DictReader(f) if r["cohort"] == "at_least_3s"}
    calls = int(rows["raw3"]["test_calls"])
    fig, ax = plt.subplots(figsize=(11.5, 4.75))
    fig.subplots_adjust(left=.227, right=.921, bottom=.205, top=.725)
    fig.text(.035, .886, "What happens when the audio changes at test time?",
             color=INK, weight="bold", size=19)
    fig.text(.035, .804, f"{calls:,} calls    /    3 seconds per role    /    Same calls in every comparison",
             color=SLATE, size=11.5)
    labels = ["Original audio", "Filtered audio", "Both versions"]
    ax.set(yticks=[0, 1, 2], yticklabels=labels, ylim=(2.47, -.47))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9, colors=INK, labelsize=11.5)
    ax.grid(axis="x", color=RULE, lw=.8)
    ax.set_axisbelow(True)
    top = max(float(r["error_pct"]) for r in rows.values())
    ax.set_xlim(0, int(top // 5 + 1) * 5 + 2)
    ax.xaxis.set_major_formatter("{x:.0f}%")
    for i, (name, keys, color) in enumerate([
        ("Original test audio", ["raw3", "band_to_raw3", "mixed_raw3"], TEAL),
        ("Filtered test audio", ["test_only3", "band3", "mixed_band3"], RUST),
    ]):
        values = [float(rows[k]["error_pct"]) for k in keys]
        bars = ax.barh([j + .154 * (2 * i - 1) for j in range(3)], values,
                       label=name, height=.257, color=color)
        ax.bar_label(bars, fmt="%.2f%%", padding=5, fontsize=11, color=INK)
    fig.text(.037, .704, "TRAINED ON", color=SLATE, size=10, weight="bold")
    ax.legend(loc="lower right", bbox_to_anchor=(1.06, .995), frameon=False,
              ncols=2, fontsize=10, handlelength=1, columnspacing=1.4, labelcolor=INK)
    fig.text(.035, .046, "Role error rate    ·    Lower is better    ·    Identical 300–3,400 Hz bandpass applied to both roles",
             size=11, color=SLATE)
    fig.savefig(HERE / "conditions.png", facecolor="white", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot()
