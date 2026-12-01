"""Plot the recorded held-out ACT comparison without rerunning or relabeling it."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    source = Path("docs/research/results/act-can-summary.json")
    evaluation = json.loads(source.read_text(encoding="utf-8"))["evaluation"]
    names = ["ACT only", "ACT + refinement", "Scripted teacher"]
    counts = [
        evaluation[k]
        for k in ("act_successes", "hybrid_successes", "teacher_successes")
    ]
    total = evaluation["trials"]
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        fig, ax = plt.subplots(figsize=(8.4, 3.8), layout="constrained")
        ax.bar(
            names,
            [100 * n / total for n in counts],
            color=["#70879b", "#d45c35", "#4a806e"],
            width=0.55,
        )
        for index, count in enumerate(counts):
            ax.text(
                index,
                100 * count / total + 3,
                f"{count}/{total}",
                ha="center",
                fontweight="bold",
                fontsize=13,
            )
        ax.set(
            ylim=(0, 114),
            yticks=[0, 25, 50, 75, 100],
            ylabel="Complete simulated transfers (%)",
        )
        ax.set_title(
            "Learned transit benefits from explicit refinement",
            loc="left",
            fontweight="bold",
            pad=15,
        )
        ax.yaxis.grid(True, color="#e5e7eb", linewidth=0.7)
        ax.set_axisbelow(True)
        fig.text(
            0.01,
            -0.02,
            "Held-out MuJoCo gripper-and-can trials · full SO-101 not simulated",
            fontsize=9,
            color="#48515b",
        )
        output = Path("docs/assets/act-comparison.png")
        fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
