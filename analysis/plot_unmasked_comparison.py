"""Plot candidate ranking performance in the two unmasked benchmarks."""

import argparse
from itertools import zip_longest
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from simulation.plot_dropout import (
    DESIGNS,
    FIGURE_WIDTH_INCHES,
    PLANTCELLCHAT,
    PLANTCELLCHAT_STYLE,
    STYLES,
)


PLANTCCC = "PlantCCC (fixed-candidate adapter)"
COMMOT = "COMMOT 0.0.3"
METHOD_COLORS = {
    **{name: style["color"] for name, style in STYLES.items()},
    PLANTCELLCHAT: PLANTCELLCHAT_STYLE["color"],
    PLANTCCC: "#9A4555",
    COMMOT: "#147E83",
}
TASKS = {
    "TRUE_vs_non_TRUE": ("TRUE vs non-TRUE", 1 / 3),
    "TRUE_vs_CONFOUNDER": ("TRUE vs CONFOUNDER", 1 / 2),
}
DESIGN_LABELS = ("A\nLigand-field transfer", "B\nSeparate spatial events")
METHOD_LABELS = {
    "SpatialDM 0.3.1": "SpatialDM",
    "Bivariate Moran": "Bivariate Moran’s I",
    "Expression + proximity": "Proximity-weighted expression",
    PLANTCELLCHAT: "PlantCellChat",
    PLANTCCC: "PlantCCC",
    COMMOT: "COMMOT",
}
FIGURE_HEIGHT_INCHES = 108 / 25.4
OUTPUT_STEM = "Fig2_benchmark_ranking"

CAPTION = """Fig. 2 Candidate-ranking performance across two semi-synthetic benchmarks.
a, b, Area under the receiver operating characteristic curve (AUROC) and c, d, average precision for TRUE versus non-TRUE (left) and TRUE versus CONFOUNDER (right). Non-TRUE candidates include the CONFOUNDER and RANDOM classes. Designs A and B use ligand-field transfer and separate spatial events, respectively, on the same Arabidopsis tissue scaffold. Each small filled circle is the score of one realization. Scores for each method and design share one x-position, so identical scores overlap. An open circle shows the mean of the ten realizations and the whisker extends one sample standard deviation on either side, clipped to [0, 1]. Grey dashed lines mark AUROC = 0.5 and the positive-class prevalence for average precision (1/3 on the left and 1/2 on the right). All methods used the same ten expression inputs and fixed candidate set within each design. Source data include the replicate scores and their summaries.
"""


def read_scores(source):
    scores = pd.read_csv(source)
    keys = ["design", "task", "method", "replicate"]
    methods = [name for name in METHOD_COLORS if name in set(scores["method"])]
    if set(methods) - {COMMOT} != set(METHOD_COLORS) - {COMMOT}:
        raise ValueError("Expected all six core comparison methods.")
    expected = pd.MultiIndex.from_product(
        [DESIGNS, TASKS, methods, range(1, 11)],
        names=keys,
    )
    observed = pd.MultiIndex.from_frame(scores[keys])
    if not observed.is_unique or len(observed) != len(expected) or not expected.isin(observed).all():
        raise ValueError("Expected ten distinct realizations per method, design, and task.")
    if not scores[["AUROC", "AP"]].apply(lambda column: column.between(0, 1)).all().all():
        raise ValueError("AUROC and AP scores must be finite values within [0, 1].")
    return scores.set_index(keys).sort_index(), methods


def summarize(scores):
    summary = scores.groupby(level=["design", "task", "method"]).agg(
        n=("AUROC", "size"),
        AUROC_mean=("AUROC", "mean"),
        AUROC_sd=("AUROC", "std"),
        AP_mean=("AP", "mean"),
        AP_sd=("AP", "std"),
    )
    for metric in ("AUROC", "AP"):
        summary[f"{metric}_rank"] = (
            summary.groupby(level=["design", "task"])[f"{metric}_mean"]
            .rank(ascending=False, method="min")
            .astype(int)
        )
    summary["AP_prevalence_reference"] = summary.index.get_level_values("task").map(
        {key: prevalence for key, (_, prevalence) in TASKS.items()}
    )
    return summary


def plot(source, output):
    scores, methods = read_scores(source)
    summary = summarize(scores)
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(
        2, 2, figsize=(FIGURE_WIDTH_INCHES, FIGURE_HEIGHT_INCHES),
        sharex=True, sharey=True,
    )
    fig.subplots_adjust(left=0.103, right=0.975, bottom=0.230, top=0.858, wspace=0.19, hspace=0.28)
    design_starts = np.arange(len(DESIGNS)) * (len(methods) + 1.5)
    within_design_center = (len(methods) - 1) / 2

    for col, (task, (task_label, prevalence)) in enumerate(TASKS.items()):
        header = axes[0, col].get_position()
        fig.text(
            (header.x0 + header.x1) / 2, 0.955, task_label,
            ha="center", va="center", fontsize=9, fontweight="semibold",
        )
        fig.add_artist(Line2D(
            [header.x0, header.x1], [0.915, 0.915],
            transform=fig.transFigure, color="#888888", linewidth=0.5,
        ))

        for row, (metric, reference) in enumerate((("AUROC", 0.5), ("AP", prevalence))):
            ax = axes[row, col]
            ax.text(
                -0.10, 1.035, "abcd"[row * 2 + col], transform=ax.transAxes,
                fontweight="bold", fontsize=8, va="bottom", ha="left", clip_on=False,
            )
            ax.axhline(reference, color="#9B9B9B", linewidth=0.65, linestyle=(0, (2, 2)), zorder=1)
            ax.axvline(design_starts.mean() + within_design_center, color="#DDDDDD", linewidth=0.55, zorder=1)
            for design, start in zip(DESIGNS, design_starts):
                for index, method in enumerate(methods):
                    key = (design, task, method)
                    color = METHOD_COLORS[method]
                    position = start + index
                    replicates = scores.loc[key, metric].to_numpy()
                    mean = summary.loc[key, f"{metric}_mean"]
                    sd = summary.loc[key, f"{metric}_sd"]
                    ax.errorbar(
                        position, mean,
                        yerr=[[min(sd, mean)], [min(sd, 1 - mean)]],
                        color=color, fmt="none", elinewidth=0.7, alpha=0.75, zorder=2,
                    )
                    ax.scatter(
                        np.full(len(replicates), position), replicates, color=color,
                        s=4, alpha=0.57, linewidths=0, clip_on=False, zorder=3,
                    )
                    ax.plot(
                        position, mean, color=color, marker="o", linestyle="none",
                        markerfacecolor="none", markersize=3.4, markeredgewidth=0.8,
                        clip_on=False, zorder=4,
                    )

            ax.set_xlim(-0.70, design_starts[-1] + len(methods) - 0.27)
            ax.set_ylim(0, 1.047)
            ax.set_xticks(design_starts + within_design_center, labels=DESIGN_LABELS)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1], labels=["0", "0.25", "0.5", "0.75", "1"])
            ax.tick_params(direction="out", length=2.4, pad=2)

    axes[0, 0].set_ylabel("AUROC", labelpad=4)
    axes[1, 0].set_ylabel("Average precision", labelpad=4)
    # Matplotlib fills legends by column. Supply the handles in column order.
    legend_methods = [
        method for column in zip_longest(methods[:4], methods[4:])
        for method in column if method is not None
    ]
    handles = [
        Line2D([], [], color=METHOD_COLORS[method], marker="o", linestyle="none",
               label=METHOD_LABELS.get(method, method), markeredgewidth=0, markersize=4.2)
        for method in legend_methods
    ]
    fig.legend(
        handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(0.52, 0.024),
        columnspacing=1.7, handletextpad=0.42, handlelength=0.8, labelspacing=0.55,
    )

    output.mkdir(parents=True, exist_ok=True)
    summary.rename(index=METHOD_LABELS, level="method").to_csv(output / "Fig2_benchmark_source.csv")
    displayed_scores = scores[["AUROC", "AP"]].rename(index=METHOD_LABELS, level="method")
    displayed_scores.to_csv(output / "Fig2_benchmark_replicates.csv")
    (output / "Fig2_caption.txt").write_text(CAPTION, encoding="utf-8")
    fig.savefig(output / f"{OUTPUT_STEM}.svg")
    fig.savefig(output / f"{OUTPUT_STEM}.pdf")
    fig.savefig(output / f"{OUTPUT_STEM}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(output / f"{OUTPUT_STEM}.png", dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path,
        default=directory / "commot" / "combined" / "unmasked_comparison_replicate_scores.csv",
    )
    parser.add_argument(
        "--output", type=Path,
        default=directory.parents[1] / "output" / "R2_comparative_revision" / "Fig2",
    )
    options = parser.parse_args()
    plot(options.source, options.output)
