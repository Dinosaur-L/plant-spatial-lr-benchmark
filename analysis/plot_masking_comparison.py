"""Draw the eight-panel expression-masking comparison from the verified scores."""

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from assemble_dropout_comparison import METRIC_INDEX
from plot_unmasked_comparison import FIGURE_WIDTH_INCHES, METHOD_COLORS, METHOD_LABELS
from simulation.run_benchmark import RATES, TASKS


DIRECTORY = Path(__file__).resolve().parent
DESIGNS = {"original": "A  Ligand-field transfer", "alternative": "B  Separate spatial events"}
TASK_LABELS = {
    "TRUE_vs_CONFOUNDER": "TRUE vs CONFOUNDER",
    "TRUE_vs_non_TRUE": "TRUE vs non-TRUE",
}
METRICS = {"AUROC": "AUROC", "AP": "Average precision"}
BASELINE_COLOR = "#ECEFF1"

CAPTION = """Fig. 3 Sensitivity of candidate ranking to expression masking.
a–d, Area under the receiver operating characteristic curve (AUROC). e–h, Average precision (AP). The left two columns show ligand-field transfer (design A) and the right two show separate spatial events (design B). Within each design, the first column compares TRUE with CONFOUNDER and the second compares TRUE with all non-TRUE candidates, including CONFOUNDER and RANDOM. Rows list scoring methods and columns within each heatmap list masking rates. Cell numbers are mean scores across ten realizations, rounded to two decimal places. Grey cells show the 0% masking reference. For each other cell, colour shows the mean of the within-realization differences from the corresponding 0% score. Blue indicates a decrease and orange indicates an increase. The colour scale is shared by all panels.
The same ten realizations were evaluated at all five masking rates within each design. Nested random masks were applied to detected count entries and shared across methods, with fixed spots and candidate lists. Counts were normalized using full spot libraries after masking. Individual scores, means and sample standard deviations are provided as source data.
"""


def read_summary(source):
    records = pd.read_csv(source)
    expected = pd.MultiIndex.from_product(
        [DESIGNS, TASKS, RATES, METHOD_COLORS, range(1, 11)], names=METRIC_INDEX,
    ).sort_values()
    if not pd.MultiIndex.from_frame(records[METRIC_INDEX]).sort_values().equals(expected):
        raise ValueError("Expected all seven methods with ten realizations at each design, task and masking rate.")
    if not all(records[metric].between(0, 1).all() for metric in ("AUROC", "AP")):
        raise ValueError("AUROC and AP must be in [0, 1].")

    keys = [key for key in METRIC_INDEX if key != "dropout_pct"]
    baseline = records.loc[records["dropout_pct"].eq(0), [*keys, *METRICS]]
    records = records.merge(baseline, on=keys, suffixes=("", "_baseline"), validate="many_to_one")
    for metric in METRICS:
        initial = records.pop(f"{metric}_baseline")
        records[f"{metric}_change_from_0pct"] = records[metric] - initial

    groups = records.groupby(["design", "task", "method", "dropout_pct"])
    if not groups[["positives", "candidates"]].nunique().eq(1).all().all():
        raise ValueError("Class counts differ within an evaluation group.")
    summary = groups.agg(
        n=("replicate", "size"), candidates=("candidates", "first"), positives=("positives", "first"),
        AUROC_mean=("AUROC", "mean"), AUROC_sd=("AUROC", "std"),
        AP_mean=("AP", "mean"), AP_sd=("AP", "std"),
        AUROC_change_mean=("AUROC_change_from_0pct", "mean"), AUROC_change_sd=("AUROC_change_from_0pct", "std"),
        AP_change_mean=("AP_change_from_0pct", "mean"), AP_change_sd=("AP_change_from_0pct", "std"),
    )
    summary["AP_prevalence_reference"] = summary["positives"] / summary["candidates"]
    return records, summary


def heatmap(ax, scores, metric, cmap, norm, bottom, show_methods):
    methods = list(METHOD_COLORS)
    grid = scores.unstack("dropout_pct").reindex(index=methods, level="method")
    means = grid[f"{metric}_mean"].loc[:, list(RATES)].to_numpy()
    changes = grid[f"{metric}_change_mean"].loc[:, list(RATES)].to_numpy(copy=True)
    changes[:, 0] = np.nan
    ax.pcolormesh(np.arange(len(RATES) + 1), np.arange(len(methods) + 1), changes,
                  cmap=cmap, norm=norm, edgecolors="white", linewidth=0.4, shading="flat")
    ax.axvline(1, color="#9BA2AA", linewidth=0.52)
    colors = cmap(norm(changes))
    for (row, column), score in np.ndenumerate(means):
        brightness = np.dot(colors[row, column, :3], [0.2126, 0.7152, 0.0722])
        ax.text(column + 0.5, row + 0.5, f"{score:.2f}", ha="center", va="center",
                color="white" if brightness < 0.50 else "#17232C", fontsize=6.2)

    ax.set_ylim(len(methods), 0)
    ax.set_xlim(0, len(RATES))
    ax.set_xticks(np.arange(len(RATES)) + 0.5, labels=RATES)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, pad=2, labelbottom=bottom, labelsize=6.5)
    ax.spines[:].set_visible(False)

    if show_methods:
        rows = np.arange(len(methods)) + 0.5
        labels = ax.get_yaxis_transform()
        ax.scatter(np.full(len(methods), -0.051), rows, transform=labels, s=8, marker="o",
                   color=list(METHOD_COLORS.values()), linewidths=0, clip_on=False)
        for method, position in zip(methods, rows):
            ax.text(-0.097, position, METHOD_LABELS.get(method, method), transform=labels,
                    fontsize=6.4, ha="right", va="center", clip_on=False)


def draw(records, summary, output):
    fig = plt.figure(figsize=(FIGURE_WIDTH_INCHES, 108 / 25.4))
    grid = fig.add_gridspec(2, 5, left=0.245, right=0.984, top=0.839, bottom=0.212,
                            width_ratios=(1, 1, 0.10, 1, 1), wspace=0.095, hspace=0.205)

    max_change = summary[[f"{metric}_change_mean" for metric in METRICS]].abs().max().max()
    limit = max(0.05, np.ceil(max_change * 20) / 20)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    cmap = LinearSegmentedColormap.from_list("masking_change", ("#275781", "#F9F8F5", "#A74621"))
    cmap.set_bad(BASELINE_COLOR)

    axes = []
    for row, (metric, label) in enumerate(METRICS.items()):
        for col, (design, task) in enumerate((d, t) for d in DESIGNS for t in TASK_LABELS):
            ax = fig.add_subplot(grid[row, (0, 1, 3, 4)[col]])
            data = summary.xs((design, task), level=("design", "task"), drop_level=True)
            heatmap(ax, data, metric, cmap, norm, bottom=row == 1, show_methods=col == 0)
            ax.text(0, 1.024, "abcdefgh"[4 * row + col], transform=ax.transAxes,
                    fontsize=8, fontweight="bold", ha="left", va="bottom", clip_on=False)
            pos = ax.get_position()
            if row == 0:
                fig.text((pos.x0 + pos.x1) / 2, 0.886, TASK_LABELS[task], ha="center", va="center", fontsize=7)
            if col == 0:
                fig.text(0.022, (pos.y0 + pos.y1) / 2, label, rotation=90, ha="center", va="center", fontsize=8)
            axes.append(pos)

    for i, label in enumerate(DESIGNS.values()):
        start, end = axes[2 * i].x0, axes[2 * i + 1].x1
        fig.text((start + end) / 2, 0.960, label, ha="center", va="center", fontsize=9, fontweight="semibold")
        fig.add_artist(Line2D([start, end], [0.931, 0.931], transform=fig.transFigure,
                              color="#9BA2AA", linewidth=0.55))

    center = (grid.left + grid.right) / 2
    fig.text(center, 0.158, "Masking rate (% of detected entries)", ha="center", va="center")
    fig.text(center, 0.119, "Cell values show mean AUROC or AP", ha="center", va="center", fontsize=6.5)
    cax = fig.add_axes([center - 0.21, 0.077, 0.42, 0.020])
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                        ticks=np.linspace(-limit, limit, 5))
    bar.ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: "0" if value == 0 else f"{value:+.2f}"))
    bar.ax.tick_params(length=1.6, width=0.5, labelsize=6.5, pad=1.5)
    bar.outline.set_linewidth(0.45)
    bar.set_label("Mean paired change from 0% masking", fontsize=7, labelpad=1.7)

    output.mkdir(parents=True, exist_ok=True)
    prefix = output / "Fig3_dropout"
    summary.rename(index=METHOD_LABELS, level="method").to_csv(f"{prefix}_source.csv", encoding="utf-8-sig")
    records.replace({"method": METHOD_LABELS}).to_csv(f"{prefix}_replicates.csv", index=False, encoding="utf-8-sig")
    (output / "Fig3_caption.txt").write_text(CAPTION, encoding="utf-8")
    fig.savefig(prefix.with_suffix(".svg"))
    fig.savefig(prefix.with_suffix(".pdf"))
    fig.savefig(prefix.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(prefix.with_suffix(".png"), dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DIRECTORY / "dropout_extended" / "replicate_metrics_all.csv")
    parser.add_argument("--output", type=Path, default=DIRECTORY.parents[1] / "output" / "R2_comparative_revision")
    args = parser.parse_args()
    rows, aggregate = read_summary(args.source)
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7,
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    draw(rows, aggregate, args.output / "Fig3")
