"""Draw two aggregate-only figures for the 119 follow-up."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle


HERE = Path(__file__).resolve().parent
INK, SLATE, RULE = "#142B3E", "#465D70", "#DCE4EA"
TEAL, RUST = "#007C76", "#C34E23"


def read_scores():
    with (HERE / "results/study_scores.csv").open(encoding="utf-8", newline="") as f:
        return {(r["method"], r["condition"]): r for r in csv.DictReader(f)
                if r["cohort"] == "final"}


def header(title, subtitle, height):
    fig = plt.figure(figsize=(12, height), facecolor="white")
    fig.text(.03, .91, title, size=21, weight="bold", color=INK)
    fig.text(.032, .844, subtitle, size=12, color=SLATE)
    return fig


def score_plot(data):
    n = int(data["raw", "raw"]["calls"])
    fig = header("Filtering out high frequencies lowers both role scores",
                 f"{n:,} held-out calls    /    Mean scores of a fixed model trained on original audio", 6.18)
    rows = [
        ("Original audio", data["raw", "raw"]),
        ("Reduce < 300 Hz", data["raw", "highpass"]),
        ("Reduce > 3,400 Hz", data["raw", "lowpass"]),
        ("300–3,400 Hz", data["raw", "band"]),
        ("Band + score offset", data["centered", "band"]),
    ]
    ax = fig.add_axes([.207, .192, .545, .516])
    ax.set(ylim=(4.5, -.5), yticks=range(5), yticklabels=[k for k, _ in rows])
    ax.tick_params(length=0, pad=10, labelsize=11.5, colors=INK)
    ax.tick_params(axis="x", labelsize=10.5, colors=SLATE)
    ax.grid(axis="x", color=RULE, lw=.8)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.axvline(0, color=SLATE, lw=1.4, ls=(0, (4, 3)))
    for i, (_, r) in enumerate(rows):
        a, b = (float(r[k + "_mean_logit"]) for k in ("dispatcher", "caller"))
        ax.hlines(i, a, b, lw=2.5, color="#9AAEBC")
        for val, color, marker, role in [(a, TEAL, "o", "Dispatcher"), (b, RUST, "D", "Caller")]:
            ax.scatter(val, i, s=80, color=color, edgecolor="white", lw=.9,
                       marker=marker, label=role if i == 0 else None, zorder=3)
        y = .708 - (i + .5) * .516 / 5
        for x, value in [(.815, f"{float(r['error_pct']):.2f}%"), (.93, f"{float(r['auc']):.3f}")]:
            fig.text(x, y, value, size=12, color=INK, ha="center", va="center")
    ax.margins(x=.06)
    ax.legend(loc="lower left", bbox_to_anchor=(-.035, 1.012), frameon=False, ncol=2,
              labelcolor=INK, fontsize=11.5, handletextpad=.15, columnspacing=1.3)
    for x, label in [(.815, "Error"), (.93, "AUC")]:
        fig.text(x, .747, label, ha="center", weight="bold", color=SLATE, size=11)
    fig.text(.03, .046, "Scores above zero predict caller. The offset comes from training pairs and leaves the score ordering intact.",
             size=11.5, color=SLATE)
    fig.savefig(HERE / "role-scores.png", dpi=160)
    plt.close(fig)


def transfer_plot(data):
    rows = [("Original only", "raw"), ("Two input versions", "mixed"),
            ("Five input versions", "expanded"), ("Score offset", "centered"),
            ("Condition-specific fit", "matched")]
    cols = [("Original", "raw"), ("300–3,400\nHz", "band"), ("300–3,000\nHz", "upper3000"),
            ("Order 2", "order2"), ("Half gain", "gain"), ("25% zero\ntail", "silence")]
    n = int(data["raw", "raw"]["calls"])
    fig = header("How well do the models handle changes in the audio?",
                 f"Role error rate    /    Same {n:,} calls in every cell    /    Lower is better", 6.95)
    palette = LinearSegmentedColormap.from_list("error", ["#DFEFEC", "#F5F5F0", "#F4D4B9", "#B84D24", "#923C20"])
    ax = fig.add_axes([.03, .165, .946, .586])
    ax.set(xlim=(-2.42, 6), ylim=(5.9, -.98))
    ax.axis("off")
    for j, (title, _) in enumerate(cols):
        ax.text(j + .5, -.54, title, ha="center", va="center", color=SLATE, weight="bold", size=11)
    for y, text in [(-.45, "ONE FIXED MODEL"), (3.40, "KNOWN FILTER")]:
        ax.text(-2.4, y, text, color=TEAL, size=10.5, weight="bold", va="center")
    for i, (title, method) in enumerate(rows):
        row = i if i < 3 else i + .77
        ax.text(-2.4, row + .48, title, color=INK, size=12.5, va="center")
        for j, (_, key) in enumerate(cols):
            item = data[method, key]
            value = float(item["error_pct"])
            ax.add_patch(Rectangle((j+.016, row+.03), .968, .94,
                                   fc=palette(min(1.0, value / 50)), ec="none"))
            single = ""
            if int(item["caller_wrong"]) == n and not int(item["dispatcher_wrong"]):
                single = "All dispatcher"
            if int(item["dispatcher_wrong"]) == n and not int(item["caller_wrong"]):
                single = "All caller"
            if single:
                ax.text(j+.5, row+.735, single, size=9, va="center", ha="center", color="white")
            ax.text(j+.5, row+(.36 if single else .5), f"{value:.2f}%", size=12.5, va="center", ha="center",
                    color="white" if value >= 35 else INK, weight="bold")
    fig.text(.033, .09, "All models were trained without padding. On padded audio, the bottom two rows use the 300–3,400 Hz",
             color=SLATE, size=11.3)
    fig.text(.033, .044, "offset and classifier, respectively.", color=SLATE, size=11.3)
    fig.savefig(HERE / "transfer.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    scores = read_scores()
    score_plot(scores)
    transfer_plot(scores)
