"""Export the simulation examples and maize sensitivity figures for the comparative revision."""

from argparse import ArgumentParser
from pathlib import Path
import sys

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd


BENCHMARK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK))
from plot_unmasked_comparison import FIGURE_WIDTH_INCHES, METHOD_COLORS, METHOD_LABELS
from plot_fig5_maize import DISPLAY


DESIGNS = {"original": "A  Ligand-field transfer", "alternative": "B  Separate spatial events"}
EXAMPLES = ("T01", "C01")
ROLES = ("ligand", "receptor")
FIG_S1 = """Fig. S1 Spatial examples from the two simulations and raw-count template checks for design B.
a, b, Log-normalized ligand and receptor expression on the 496 retained Arabidopsis spots for candidates T01 (TRUE) and C01 (CONFOUNDER) in expression realization 1 of designs A and B. All maps share a colour scale.
c, d, Mean raw counts per spot and fractions of spots with detected expression, respectively, for the 18 distinct TRUE-gene templates in design B. Each point is one template and expression realization (18 templates across ten realizations). Dashed lines indicate equality between the empirical template and the corresponding resampled count vector.
"""
FIG_S2 = """Fig. S2 Sensitivity of maize permutation results to the spatial reference and candidate prior.
a, b, Minimum Benjamini–Hochberg-adjusted empirical P value across the 180 common PlantPhoneDB candidates in rep3 and rep4, respectively. References used tissue domains alone or their intersection with coordinate blocks of width 100, 200 or 400 units.
c, d, Corresponding values for the 983 distinct-gene PlantCellChatDB candidates. The same two sections were compared using tissue domains alone or their intersection with 200-unit coordinate blocks.
Four methods were evaluated on raw counts using 9,999 receptor-profile permutations per condition. Adjustment was applied within each method, section, reference and candidate panel. The dashed line indicates q = 0.05. The source data give the minimum q and the number of passing candidates for each group.
"""


def export(fig, output, stem, caption):
    prefix = output / stem
    fig.savefig(prefix.with_suffix(".pdf"))
    fig.savefig(prefix.with_suffix(".svg"))
    fig.savefig(prefix.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(prefix.with_suffix(".png"), dpi=400)
    (output / f"{stem.split('_', 1)[0]}_caption.txt").write_text(caption, encoding="utf-8")
    plt.close(fig)


def read_examples():
    inputs = BENCHMARK / "plantcellchat" / "inputs"
    sections = []
    for design in DESIGNS:
        root = inputs / design
        coordinates = pd.read_csv(root / "coordinates.csv").set_index("spot_id")
        expression = pd.read_csv(root / "replicate_01.csv", index_col="spot_id").loc[coordinates.index]
        pairs = pd.read_csv(root / "candidates.csv").merge(pd.read_csv(root / "evaluation_labels.csv"),
                                                          on="candidate_key", validate="one_to_one").set_index("pair_id")
        if len(coordinates) != 496 or pairs.loc[list(EXAMPLES), "label"].tolist() != ["TRUE", "CONFOUNDER"]:
            raise ValueError(f"Unexpected spot support or example labels in {design}.")
        for pair in EXAMPLES:
            for role in ROLES:
                gene = pairs.at[pair, role]
                sections.append(coordinates.assign(design=design, realization=1, pair_id=pair,
                                                   simulated_class=pairs.at[pair, "label"], role=role, gene=gene,
                                                   log_normalized_expression=expression[gene]).reset_index())
    examples = pd.concat(sections, ignore_index=True)
    if examples.groupby(["design", "pair_id", "role"]).size().tolist() != [496] * 8:
        raise ValueError("An example map is missing spots.")
    return examples


def generation_figure(output, source, alt_benchmark=None, frozen=None):
    if frozen is None:
        examples = read_examples()
        templates = pd.read_csv(alt_benchmark / "validation/bootstrap_marginals.csv")
    else:
        examples = pd.read_csv(frozen / "FigS1_example_expression.csv")
        templates = pd.read_csv(frozen / "FigS1_template_checks.csv")
    if len(templates) != 180 or templates.groupby("replicate")["gene"].nunique().tolist() != [18] * 10:
        raise ValueError("Expected 18 TRUE-gene template checks for each of ten realizations.")
    example_maximum = float(examples["log_normalized_expression"].max())
    fig = plt.figure(figsize=(FIGURE_WIDTH_INCHES, 96 / 25.4))
    maps = fig.add_gridspec(2, 4, left=0.075, right=0.968, bottom=0.527, top=0.822, wspace=0.10, hspace=0.15)
    for index, (design, design_name) in enumerate(DESIGNS.items()):
        for col, (pair, role) in enumerate((pair, role) for pair in EXAMPLES for role in ROLES):
            axis = fig.add_subplot(maps[index, col])
            values = examples.query("design == @design and pair_id == @pair and role == @role")
            dots = axis.scatter(values["x"], values["y"], c=values["log_normalized_expression"], cmap="cividis",
                                s=2.6, vmin=0, vmax=example_maximum, linewidths=0)
            axis.set_aspect("equal")
            axis.set_axis_off()
            if index == 0:
                pos = axis.get_position(original=True)
                fig.text((pos.x0 + pos.x1) / 2, 0.893, role.capitalize(), ha="center", fontsize=7)
        section_y = (0.844, 0.677)[index]
        fig.text(0.030, section_y, "ab"[index], fontsize=8, fontweight="bold", va="center")
        fig.text(0.071, section_y, design_name, fontsize=8, fontweight="semibold", va="center")
    fig.text(0.283, 0.949, "TRUE (T01)", ha="center", va="center", fontsize=8)
    fig.text(0.754, 0.949, "CONFOUNDER (C01)", ha="center", va="center", fontsize=8)
    bar_axis = fig.add_axes((0.265, 0.486, 0.41, 0.015))
    bar = fig.colorbar(dots, cax=bar_axis, orientation="horizontal", ticks=np.arange(0, example_maximum + 0.01, 2))
    bar.ax.tick_params(labelsize=6.3, length=1.8, pad=1.5)
    fig.text(0.69, 0.494, "Log-normalized expression", fontsize=6.7, va="center")

    diagnostics = fig.add_gridspec(1, 2, left=0.115, right=0.95, bottom=0.119, top=0.376, wspace=0.50)
    for i, (metric, title) in enumerate((("mean", "Mean raw count per spot"),
                                          ("detection", "Fraction of spots detected"))):
        axis = fig.add_subplot(diagnostics[0, i])
        x_values, y_values = templates[f"source_{metric}"], templates[f"generated_{metric}"]
        limit = 1.05 * max(x_values.max(), y_values.max())
        axis.plot([0, limit], [0, limit], linestyle=(0, (2, 2)), color="#929BA3", linewidth=0.7)
        axis.scatter(x_values, y_values, color="#3F6689", s=8, alpha=0.53, linewidths=0)
        axis.set(xlim=(0, limit), ylim=(0, limit), xlabel="Empirical template", ylabel="Resampled value")
        axis.tick_params(labelsize=6.6, length=2.4, pad=1.5)
        axis.set_title(title, fontsize=7.2, pad=4)
        axis.text(-0.17, 1.16, "cd"[i], transform=axis.transAxes, fontsize=8, fontweight="bold")

    examples.to_csv(source / "FigS1_example_expression.csv", index=False)
    templates.to_csv(source / "FigS1_template_checks.csv", index=False)
    export(fig, output, "FigS1_simulation_checks", FIG_S1)


def sensitivity_figure(output, source, frozen=None):
    if frozen is None:
        maize = BENCHMARK / "maize"
        fixed = pd.read_csv(maize / "two_sections_plantphonedb_180/raw_spatial_block_sensitivity.csv")
        other = pd.read_csv(maize / "two_sections_plantcellchatdb_985/raw_distinct_genes_method_summary.csv")
        fixed["reference_label"] = fixed["block_coordinate_units"].fillna(0).astype(int).map(
            {0: "Domain\nonly", 100: "100", 200: "200", 400: "400"})
        other["reference_label"] = other["null"].map({"domain": "Domain\nonly", "domain_blocks200": "200"})
        data = pd.concat([fixed.assign(candidate_prior="PlantPhoneDB"), other.assign(candidate_prior="PlantCellChatDB")],
                         ignore_index=True)
        data["method"] = data["method"].map(DISPLAY)
    else:
        data = pd.read_csv(frozen / "FigS2_null_sensitivity.csv")
        data["reference_label"] = data["reference_label"].replace({"Domain only": "Domain\nonly"})
    selected = {"PlantPhoneDB": ["Domain\nonly", "100", "200", "400"], "PlantCellChatDB": ["Domain\nonly", "200"]}
    methods = {METHOD_LABELS.get(key, key): color for key, color in METHOD_COLORS.items()
               if METHOD_LABELS.get(key, key) in set(data["method"])}
    if (len(methods) != 4 or data.candidate_prior.value_counts().to_dict() != {"PlantPhoneDB": 32, "PlantCellChatDB": 16}
            or data[["method", "reference_label"]].isna().any().any()):
        raise ValueError("Unexpected method coverage or references for maize sensitivity.")
    if not data["minimum_BH"].between(0, 1, inclusive="right").all():
        raise ValueError("The logarithmic scale requires adjusted values in (0, 1].")
    ticks = [value for value in (0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1) if value >= data.minimum_BH.min() / 2]
    fig, axes = plt.subplots(2, 2, figsize=(FIGURE_WIDTH_INCHES, 106 / 25.4))
    fig.subplots_adjust(left=0.128, right=0.97, bottom=0.235, top=0.825, hspace=0.65, wspace=0.20)
    for r, (prior, refs) in enumerate(selected.items()):
        for c, section in enumerate(("rep3", "rep4")):
            axis = axes[r, c]
            rows = data.query("candidate_prior == @prior and section == @section")
            for method, color in methods.items():
                subset = rows.query("method == @method").set_index("reference_label")
                q = subset.loc[refs, "minimum_BH"]
                axis.plot(range(len(refs)), q, color=color, marker="o", markersize=3.2, linewidth=0.95)
            axis.set_yscale("log")
            axis.set_ylim(min(ticks[0], data.minimum_BH.min() * 0.75), 1.13)
            axis.set_yticks(ticks, labels=[f"{value:g}" for value in ticks] if c == 0 else [])
            axis.yaxis.set_minor_locator(NullLocator())
            axis.set_xticks(range(len(refs)), labels=refs)
            axis.axhline(0.05, color="#8D969F", linewidth=0.65, linestyle=(0, (3, 2)), zorder=0)
            axis.tick_params(labelsize=6.7, length=2.4, pad=2)
            axis.text(-0.135, 1.025, "abcd"[2 * r + c], transform=axis.transAxes, fontsize=8, fontweight="bold")
            if r == 0:
                pos = axis.get_position()
                fig.text((pos.x0 + pos.x1) / 2, 0.935, section, ha="center", fontsize=8.8, fontweight="semibold")
    fig.text(0.549, 0.871, "PlantPhoneDB (180 candidates)", ha="center", fontsize=7.4)
    fig.text(0.549, 0.513, "PlantCellChatDB (983 distinct-gene candidates)", ha="center", fontsize=7.4)
    fig.text(0.031, 0.532, "Minimum BH q", rotation=90, ha="center", va="center", fontsize=7.1)
    fig.text(0.549, 0.144, "Spatial-block width (coordinate units)", ha="center", fontsize=7)
    handles = [Line2D([], [], color=color, marker="o", markersize=3.3, label=method, linewidth=0.95)
               for method, color in methods.items()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.51, 0.027), ncols=4,
               fontsize=6.4, handlelength=1.0, handletextpad=0.4, columnspacing=1.12)
    columns = ["candidate_prior", "section", "method", "reference_label", "spots", "tested_pairs", "minimum_BH", "BH_below_0_05"]
    source_rows = data[columns].assign(reference_label=data["reference_label"].str.replace("\n", " ", regex=False))
    source_rows.to_csv(source / "FigS2_null_sensitivity.csv", index=False)
    export(fig, output, "FigS2_maize_sensitivity", FIG_S2)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--alt-benchmark", type=Path, required=True)
    args = parser.parse_args()
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                         "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False})
    args.output.mkdir(parents=True, exist_ok=True)
    args.source.mkdir(parents=True, exist_ok=True)
    generation_figure(args.output, args.source, args.alt_benchmark)
    sensitivity_figure(args.output, args.source)
