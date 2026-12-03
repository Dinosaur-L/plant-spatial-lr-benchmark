"""Draw the paired spatial-coupling control in Fig. 4."""

import argparse
from itertools import zip_longest
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

from plot_unmasked_comparison import FIGURE_WIDTH_INCHES, METHOD_COLORS, METHOD_LABELS
from run_coupling_control import COUPLING_LEVELS
from simulation.plot_dropout import STYLES


DIRECTORY = Path(__file__).resolve().parent
CORE_METHODS = tuple(STYLES)
TASKS = {
    "TRUE versus non-TRUE": ("TRUE vs non-TRUE", 1 / 3),
    "TRUE versus CONFOUNDER": ("TRUE vs CONFOUNDER", 1 / 2),
}
METRICS = ("AUROC", "AP")
OUTPUT_STEM = "Fig4_spatial_coupling"

CAPTION = """Fig. 4 Candidate ranking across controlled spatial coupling.
a, b, Area under the receiver operating characteristic curve (AUROC). c, d, Average precision (AP). Columns show TRUE versus non-TRUE (left) and TRUE versus CONFOUNDER (right). The non-TRUE set contains CONFOUNDER and RANDOM candidates. All methods scored the same 30 candidates over 10 paired simulation realizations at each latent coupling coefficient ρ. Within each realization the 496 Arabidopsis spot locations, tissue domains, candidate labels, raw ligand maps and per-gene raw count distributions within domains were held fixed. The coefficient ρ determines the contribution of linked ligand fields to the latent receptor field used to reassign receptor counts within domains. At ρ = 0, receptor fields were generated independently of ligand fields before counts were assigned.
Circles mark means and coloured bands span ±1 sample standard deviation, clipped to [0, 1] for display. Solid lines connect the evaluated levels. Dashed grey lines indicate AUROC = 0.5 and the positive-class prevalence for AP (1/3 on the left and 1/2 on the right). Individual realization scores and summaries are provided as source data.
"""


def read_replicates(source):
    keys = ["task", "rho", "method", "replicate"]
    data = pd.read_csv(source).rename(columns={"AUPRC": "AP"}).set_index(keys).sort_index()
    seen = set(data.index.get_level_values("method"))
    if not set(CORE_METHODS).issubset(seen) or not seen.issubset(METHOD_COLORS):
        raise ValueError("The coupling results must include the four core methods and use known method identities.")
    methods = [method for method in METHOD_COLORS if method in seen]
    expected = pd.MultiIndex.from_product(
        [TASKS, COUPLING_LEVELS, methods, range(1, 11)], names=keys,
    ).sort_values()
    if not data.index.equals(expected):
        raise ValueError("Expected ten distinct realizations for each task, coupling level, and method.")
    for metric in METRICS:
        if not data[metric].between(0, 1).all():
            raise ValueError(f"{metric} values must be finite and within [0, 1].")
    return data[list(METRICS)], methods


def summarize(replicates):
    return replicates.groupby(level=["task", "method", "rho"]).agg(
        n=("AUROC", "size"),
        AUROC_mean=("AUROC", "mean"),
        AUROC_sd=("AUROC", "std"),
        AP_mean=("AP", "mean"),
        AP_sd=("AP", "std"),
    )


def plot(source, output):
    replicates, methods = read_replicates(source)
    summary = summarize(replicates)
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
        2, 2, figsize=(FIGURE_WIDTH_INCHES, 108 / 25.4), sharex=True, sharey=True,
    )
    fig.subplots_adjust(left=0.103, right=0.975, top=0.878, bottom=0.223, wspace=0.19, hspace=0.28)
    for col, (task, (label, prevalence)) in enumerate(TASKS.items()):
        for row, (metric, reference) in enumerate(zip(METRICS, (0.5, prevalence))):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(label, pad=9, fontsize=9, fontweight="semibold")
            ax.text(-0.10, 1.040, "abcd"[2 * row + col], transform=ax.transAxes,
                    fontsize=8, fontweight="bold", va="bottom", clip_on=False)
            if col == 0:
                ax.set_ylabel("AUROC" if metric == "AUROC" else "Average precision", labelpad=4)

            ax.axhline(reference, color="#9B9B9B", linewidth=0.65, linestyle=(0, (2, 2)), zorder=1)
            for method in methods:
                curve = summary.loc[(task, method)]
                mean = curve[f"{metric}_mean"]
                sd = curve[f"{metric}_sd"]
                color = METHOD_COLORS[method]
                ax.fill_between(curve.index, (mean - sd).clip(0, 1), (mean + sd).clip(0, 1),
                                color=color, alpha=0.09, linewidth=0, zorder=2)
                ax.plot(curve.index, mean, color=color, marker="o", linestyle="-",
                        linewidth=1.05, markersize=2.8, zorder=3)

            ax.set_xlim(-0.045, 0.945)
            ax.set_ylim(0, 1.045)
            ax.set_xticks(COUPLING_LEVELS, labels=[f"{level:g}" for level in COUPLING_LEVELS])
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1], labels=["0", "0.25", "0.5", "0.75", "1"])
            ax.tick_params(direction="out", length=2.4, pad=2, labelleft=(col == 0), labelbottom=(row == 1))

    center = (fig.subplotpars.left + fig.subplotpars.right) / 2
    fig.text(center, 0.126, "Latent coupling coefficient (ρ)", ha="center", va="center")
    legend_methods = [method for column in zip_longest(methods[:4], methods[4:])
                      for method in column if method is not None]
    handles = [Line2D([], [], color=METHOD_COLORS[method], marker="o", linestyle="-",
                      linewidth=1.05, markersize=2.8, label=METHOD_LABELS.get(method, method))
               for method in legend_methods]
    fig.legend(handles=handles, ncols=4, loc="lower center", bbox_to_anchor=(center, 0.018),
               columnspacing=1.35, handletextpad=0.45, handlelength=1.6, labelspacing=0.52)

    output.mkdir(parents=True, exist_ok=True)
    summary.rename(index=METHOD_LABELS, level="method").to_csv(output / "Fig4_coupling_source.csv")
    replicates.rename(index=METHOD_LABELS, level="method").to_csv(output / "Fig4_coupling_replicates.csv")
    (output / "Fig4_caption.txt").write_text(CAPTION, encoding="utf-8")
    fig.savefig(output / f"{OUTPUT_STEM}.svg")
    fig.savefig(output / f"{OUTPUT_STEM}.pdf")
    fig.savefig(output / f"{OUTPUT_STEM}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(output / f"{OUTPUT_STEM}.png", dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DIRECTORY / "coupling_extended" / "replicate_metrics_all.csv")
    parser.add_argument("--output", type=Path, default=DIRECTORY.parents[1] / "output" / "R2_comparative_revision" / "Fig4")
    args = parser.parse_args()
    plot(args.source, args.output)
