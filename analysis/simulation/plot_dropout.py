"""Plot masking sensitivity for the two-design comparison."""

from pathlib import Path
import argparse

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd


STYLES = {
    "SpatialDM 0.3.1": {"color": "#325E95", "marker": "o", "linestyle": "-"},
    "Bivariate Moran": {"color": "#44734F", "marker": "s", "linestyle": "--"},
    "Expression + proximity": {"color": "#A35D2A", "marker": "^", "linestyle": "-."},
    "Expression product": {"color": "#555555", "marker": "D", "linestyle": ":"},
}
PLANTCELLCHAT = "PlantCellChat spatial (fixed candidates)"
PLANTCELLCHAT_STYLE = {"color": "#845182", "marker": "P", "linestyle": (0, (4, 2, 1, 2, 1, 2))}
DESIGNS = {"original": "Ligand-field transfer", "alternative": "Separate spatial events"}
TASKS = {"TRUE_vs_CONFOUNDER": "TRUE vs CONFOUNDER", "TRUE_vs_non_TRUE": "TRUE vs non-TRUE"}
FIGURE_WIDTH_INCHES = 174 / 25.4
FIGURE_HEIGHT_INCHES = 108 / 25.4


def plot(source, output, plantcellchat=None):
    summary = pd.read_csv(source)
    if len(summary) != 80 or set(summary["n"]) != {10}:
        raise ValueError("Expected 80 design/task/rate/method summaries, all with ten realizations.")
    if set(summary["method"]) != set(STYLES):
        raise ValueError("The four method names must match the style definitions.")
    styles = STYLES.copy()
    if plantcellchat:
        extra = pd.read_csv(plantcellchat).loc[lambda rows: rows["method"].eq(PLANTCELLCHAT)].copy()
        if len(extra) != 20 or set(extra["n"]) != {10}:
            raise ValueError("Expected 20 fixed-candidate PlantCellChat summaries, each with ten realizations.")
        denominators = summary[["design", "task", "candidates", "positives"]].drop_duplicates()
        extra = extra.merge(denominators, on=["design", "task"], validate="many_to_one")
        if len(extra) != 20:
            raise ValueError("The PlantCellChat design/task labels do not match the shared benchmark.")
        summary = pd.concat([summary, extra], ignore_index=True)
        styles[PLANTCELLCHAT] = PLANTCELLCHAT_STYLE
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
    fig, axes = plt.subplots(2, 4, figsize=(FIGURE_WIDTH_INCHES, FIGURE_HEIGHT_INCHES),
                             sharex=True, sharey=True)
    fig.subplots_adjust(left=0.083, right=0.987, bottom=0.215, top=0.84, wspace=0.23, hspace=0.28)
    for index, (design, design_label) in enumerate(DESIGNS.items()):
        left, right = axes[0, 2*index].get_position(), axes[0, 2*index+1].get_position()
        fig.text((left.x0 + right.x1) / 2, 0.96, design_label, ha="center", va="center", fontsize=9,
                 fontweight="semibold")
        fig.add_artist(Line2D([left.x0, right.x1], [0.925, 0.925], transform=fig.transFigure,
                              color="#888888", linewidth=0.5))
        for task_index, (task, task_label) in enumerate(TASKS.items()):
            col = index * 2 + task_index
            sub = summary.loc[summary["design"].eq(design) & summary["task"].eq(task)]
            reference = (sub["positives"] / sub["candidates"]).unique()
            if len(reference) != 1:
                raise ValueError("Average precision's prevalence reference must be fixed within a task.")
            axes[0, col].set_title(task_label, fontsize=7, pad=6)
            for row, (metric, chance) in enumerate([("AUROC", 0.5), ("AP", reference[0])]):
                ax = axes[row, col]
                ax.text(-0.14, 1.04, "abcdefgh"[row*4 + col], transform=ax.transAxes,
                        fontweight="bold", fontsize=8, va="bottom", ha="left", clip_on=False)
                ax.axhline(chance, color="#9B9B9B", linewidth=0.65, linestyle=(0, (2, 2)), zorder=1)
                for method, style in styles.items():
                    values = sub.loc[sub["method"].eq(method)].sort_values("dropout_pct")
                    dropout = values["dropout_pct"].to_numpy()
                    if list(dropout) != [0, 20, 40, 60, 80]:
                        raise ValueError("Condition is missing an expected masking rate.")
                    mean = values[f"{metric}_mean"].to_numpy()
                    sd = values[f"{metric}_sd"].to_numpy()
                    ax.fill_between(dropout, (mean-sd).clip(0, 1), (mean+sd).clip(0, 1), color=style["color"],
                                    alpha=0.11, linewidth=0)
                    ax.plot(dropout, mean, **style, linewidth=1.05, markersize=3.0)
                ax.set_xlim(-4, 84)
                ax.set_ylim(0, 1.035)
                ax.set_xticks([0, 20, 40, 60, 80])
                ax.set_yticks([0, 0.25, 0.5, 0.75, 1], labels=["0", "0.25", "0.5", "0.75", "1"])
                ax.tick_params(direction="out", length=2.4, pad=2)
    axes[0, 0].set_ylabel("AUROC", labelpad=4)
    axes[1, 0].set_ylabel("Average precision", labelpad=4)
    fig.text(0.535, 0.126, "Masking rate (% of detected entries)", ha="center", va="center")
    handles = [Line2D([], [], **style, label="PlantCellChat" if method == PLANTCELLCHAT else method,
                      linewidth=1.05, markersize=3) for method, style in styles.items()]
    fig.legend(handles=handles, ncol=len(styles), loc="lower center", bbox_to_anchor=(0.535, 0.031),
               columnspacing=1.1, handletextpad=0.38, handlelength=2)

    output.mkdir(parents=True, exist_ok=True)
    source_columns = ["design", "task", "dropout_pct", "method", "n", "candidates", "positives",
                      "AUROC_mean", "AUROC_sd", "AP_mean", "AP_sd"]
    summary[source_columns].to_csv(output / "Fig3_dropout_source.csv", index=False)
    fig.savefig(output / "Fig3_dropout.svg")
    fig.savefig(output / "Fig3_dropout.pdf")
    fig.savefig(output / "Fig3_dropout.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(output / "Fig3_dropout.png", dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    directory = Path(__file__).resolve().parent
    parser.add_argument("--source", type=Path, default=directory / "results" / "summary.csv")
    parser.add_argument("--output", type=Path, default=directory / "figures")
    parser.add_argument("--plantcellchat", type=Path, help="Include the fixed-candidate PlantCellChat results.")
    opts = parser.parse_args()
    plot(opts.source, opts.output, opts.plantcellchat)
