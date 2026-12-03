"""Draw the two-section raw-count maize comparison on one common candidate panel."""

import argparse
from itertools import zip_longest
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from plot_unmasked_comparison import FIGURE_WIDTH_INCHES, METHOD_COLORS, METHOD_LABELS, PLANTCELLCHAT


DIRECTORY = Path(__file__).resolve().parent
ARCHIVE = DIRECTORY / "maize" / "two_sections_plantphonedb_180"
SECTIONS = {"rep3": 7066, "rep4": 8984}
REFERENCES = {"domain": "domain_raw_B9999", "domain_block": "domain_blocks200_raw_B9999"}
ARCHIVED_METHODS = {
    "SpatialDM 0.3.1 (global z)": "SpatialDM 0.3.1",
    "Bivariate Moran": "Bivariate Moran",
    "Expression + proximity": "Expression + proximity",
    "Expression product": "Expression product",
    PLANTCELLCHAT: PLANTCELLCHAT,
}
DISPLAY = {raw: METHOD_LABELS.get(key, key) for raw, key in ARCHIVED_METHODS.items()}
METHODS = {METHOD_LABELS.get(key, key): color for key, color in METHOD_COLORS.items()
           if key in ARCHIVED_METHODS.values()}
IDENTITY = ["pair_id", "ligand", "receptor"]
DOMAIN_COLORS = {
    "IMT": "#73569B", "IM": "#B78EBD", "IMP": "#D280A7",
    "MI": "#5D91AE", "MB": "#596493", "ME": "#5E8562",
    "Vas": "#BE9B49", "Cortex": "#C48952", "Pitch-1": "#796754",
    "Pitch-2": "#A49A82", "Cluster4": "#A3A5AB",
    "Cluster9": "#3B9B91", "Cluster10": "#CE6E60", "Cluster11": "#87954B",
}

CAPTION = """Fig. 5 Candidate ranking and conditional permutation evidence in two maize ear sections.
a, b, Retained Stereo-seq bin50 spots in B73 maize ear sections rep3 (STSP0007368) and rep4 (STSP0007369). Colours indicate the source tissue annotations. The maps use a common coordinate scale and rep4 is rotated by 90° for display. The scale bar indicates 1,000 units of the original coordinates.
c, Number of the 180 common PlantPhoneDB candidate pairs with Benjamini–Hochberg q < 0.05. All five methods use 9,999 receptor-profile permutations within tissue domains or within the intersection of tissue domains and square blocks spanning 200 coordinate units. The ligand profile, candidate set and spatial geometry are fixed. Empirical upper-tail P values use the plus-one correction and adjustment is applied separately within each section, method and reference.
d, Spearman rank correlation of observed scores for the same 180 directed pairs in rep3 and rep4 across the five methods in c. The scores use library-normalized, log-transformed raw counts. PlantCellChat uses the mean spatial probability over ordered distinct spots. Source data include candidate-level permutation tests and observed scores.
"""


def confirm_permutation_table(table, observed, null, pairs, methods):
    if observed.shape != (180, len(methods)) or null.shape != (9999, *observed.shape):
        raise ValueError("Unexpected dimensions for 180 pairs and 9,999 permutations.")
    p = (1 + np.count_nonzero(null >= observed - 1e-12, axis=0)) / 10000
    order = p.argsort(axis=0)
    sorted_p = np.take_along_axis(p, order, axis=0)
    tail_min = np.minimum.accumulate((sorted_p * 180 / np.arange(1, 181)[:, None])[::-1], axis=0)[::-1]
    q = np.empty_like(p)
    np.put_along_axis(q, order, np.minimum(tail_min, 1), axis=0)
    rows = table.set_index(["method", "pair_id"])
    for col, method in enumerate(methods):
        actual = rows.loc[method].loc[pairs]
        expected = np.column_stack((observed[:, col], p[:, col], q[:, col]))
        np.testing.assert_allclose(actual[["observed_score", "empirical_P", "BH_within_method"]],
                                   expected, rtol=0, atol=1e-12)


def read_figure_data():
    spots, tables = [], []
    fitted = ARCHIVE / "plantcellchat_raw"
    for section, expected_spots in SECTIONS.items():
        data = {}
        map_hashes = {}
        for reference, suffix in REFERENCES.items():
            folder = ARCHIVE / f"{section}_{suffix}"
            info = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            map_hashes[reference] = info["permutation_seed_and_group_map_sha256"]
            panel = pd.read_csv(folder / "spot_qc.csv").query("retained").reset_index(drop=True)
            if len(panel) != expected_spots or panel.duplicated(["x", "y"]).any() or panel["detected_genes"].min() < 200:
                raise ValueError(f"Incorrect spot support in {section}.")
            data[reference] = panel
            table = pd.read_csv(folder / "candidate_scores.csv")
            with np.load(folder / "permutation_scores.npz") as check:
                confirm_permutation_table(table, check["observed"], check["null_scores"], check["pair_ids"], check["methods"])
            tables.append(table.assign(section=section, reference=reference))
        pd.testing.assert_frame_equal(data["domain"], data["domain_block"])
        spots.append(data["domain"].assign(section=section))

        plantcellchat = pd.read_csv(fitted / f"{section}_candidate_scores.csv")
        protocol = json.loads((fitted / f"{section}_protocol.json").read_text(encoding="utf-8"))
        if protocol["map_sha256"] != map_hashes:
            raise ValueError(f"PlantCellChat uses a different permutation sequence in {section}.")
        with np.load(fitted / f"{section}_permutation_scores.npz") as check:
            for index, reference in enumerate(check["references"]):
                block = plantcellchat.loc[plantcellchat["reference"].eq(reference)]
                confirm_permutation_table(block, check["observed"][:, None], check["null_scores"][index, :, :, None],
                                          check["pair_ids"], [PLANTCELLCHAT])
        tables.append(plantcellchat)

    scores = pd.concat(tables, ignore_index=True)
    scores["method"] = scores["method"].map(DISPLAY)
    panel = scores[IDENTITY].drop_duplicates()
    index = ["section", "reference", "method", "pair_id"]
    expected = pd.MultiIndex.from_product([SECTIONS, REFERENCES, METHODS, sorted(panel["pair_id"])], names=index).sort_values()
    if len(panel) != 180 or not panel["pair_id"].is_unique or not pd.MultiIndex.from_frame(scores[index]).sort_values().equals(expected):
        raise ValueError("The sections must share one complete 180-pair panel for all five methods.")
    paired = scores.pivot(index=["section", "method", "pair_id"], columns="reference", values="observed_score")
    np.testing.assert_allclose(paired["domain"], paired["domain_block"], rtol=0, atol=1e-12)

    counts = (scores.assign(passing=scores["BH_within_method"].lt(0.05))
              .groupby(index[:3], as_index=False).agg(passing_pairs=("passing", "sum"), tested_pairs=("passing", "size")))
    complete = pd.MultiIndex.from_product([SECTIONS, REFERENCES, METHODS], names=index[:3])
    counts = counts.set_index(index[:3]).loc[complete].reset_index()
    counts["null_evaluated"] = True
    observation_cols = ["section", "method", *IDENTITY, "observed_score", "observed_rank"]
    observed = scores.loc[scores["reference"].eq("domain"), observation_cols].copy()
    cross = observed.pivot(index=["method", "pair_id"], columns="section", values="observed_score")
    comparison = []
    for method in METHODS:
        paired_scores = cross.loc[method]
        comparison.append({"method": method,
                           "spearman_rep3_rep4": paired_scores["rep3"].corr(paired_scores["rep4"], method="spearman"),
                           "tested_pairs": len(paired_scores)})
    agreement = pd.DataFrame(comparison)
    if not agreement["spearman_rep3_rep4"].between(-1, 1).all():
        raise ValueError("All five methods require finite cross-section correlations.")
    return pd.concat(spots, ignore_index=True), scores, counts, agreement, observed


def draw_tissues(fig, spots):
    grid = fig.add_gridspec(1, 2, left=0.049, right=0.978, top=0.887, bottom=0.551, wspace=0.128)
    views = []
    for section in SECTIONS:
        panel = spots.loc[spots["section"].eq(section)]
        xy = panel[["x", "y"]].to_numpy(float)
        if section == "rep4":
            xy = np.column_stack((-xy[:, 1], xy[:, 0]))
        xy -= (xy.min(axis=0) + xy.max(axis=0)) / 2
        views.append((section, panel, xy))
    extent = np.max([np.ptp(xy, axis=0) for _, _, xy in views], axis=0)
    half_x, half_y = (extent + [480, 540]) / 2
    for i, (section, panel, xy) in enumerate(views):
        ax = fig.add_subplot(grid[0, i])
        ax.scatter(xy[:, 0], xy[:, 1], c=panel["domain"].map(DOMAIN_COLORS), s=1.6, linewidths=0)
        ax.set_xlim(-half_x, half_x)
        ax.set_ylim(-half_y, half_y)
        ax.set_aspect("equal")
        ax.set_axis_off()
        pos = ax.get_position(original=True)
        center = (pos.x0 + pos.x1) / 2
        fig.text(pos.x0, 0.949, "ab"[i], fontsize=8, fontweight="bold", va="center")
        fig.text(center, 0.950, section, fontsize=9, fontweight="semibold", ha="center", va="center")
        fig.text(center, 0.917, f"{len(panel):,} retained spots", fontsize=7, ha="center", va="center")
        if i == 1:
            end = half_x - 160
            ax.hlines(-half_y + 270, end - 1000, end, color="#243039", linewidth=0.95)
            ax.text(end - 500, -half_y + 140, "1,000 units", fontsize=6, ha="center", va="top")

    domains = [label for label in DOMAIN_COLORS if label in set(spots["domain"])]
    if set(domains) != set(spots["domain"]):
        raise ValueError("A tissue domain has no specified colour.")
    order = [item for col in zip_longest(domains[:7], domains[7:]) for item in col if item is not None]
    handles = [Line2D([], [], marker="o", linestyle="none", markersize=3.6, markeredgewidth=0,
                      color=DOMAIN_COLORS[domain], label=domain) for domain in order]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.516, 0.541), ncols=7,
               fontsize=6.6, handlelength=0.72, handletextpad=0.35, columnspacing=1.15, labelspacing=0.47)


def draw_comparison(fig, counts, agreement):
    layout = fig.add_gridspec(1, 2, left=0.241, right=0.962, top=0.363, bottom=0.124,
                              wspace=0.22, width_ratios=(1.12, 1))
    matrix, ranks = (fig.add_subplot(layout[0, index]) for index in (0, 1))
    methods = list(METHODS)
    rows = np.arange(len(methods)) + 0.5
    columns = pd.MultiIndex.from_product([SECTIONS, REFERENCES])
    values = counts.pivot(index="method", columns=["section", "reference"], values="passing_pairs")
    values = values.loc[methods, columns].to_numpy(dtype=int)
    matrix.pcolormesh(np.arange(len(columns) + 1), np.arange(len(methods) + 1), values > 0, vmin=0, vmax=1,
                       cmap=ListedColormap(["#EDF0F2", "#325E95"]), shading="flat",
                       linewidth=0.75, edgecolors="white")
    matrix.axvline(2, color="white", linewidth=2.1)
    for (row, col), value in np.ndenumerate(values):
        matrix.text(col + 0.5, row + 0.5, f"{value:d}", fontsize=7.0, ha="center", va="center",
                    color="white" if value > 0 else "#30404C", fontweight="semibold" if value > 0 else "normal")
    matrix.set_ylim(len(methods), 0)
    matrix.set_xlim(0, 4)
    matrix.set_axis_off()
    for i, section in enumerate(SECTIONS):
        left = 0.5 * i
        matrix.text(left + 0.25, 1.215, section, transform=matrix.transAxes,
                    fontsize=7.2, fontweight="semibold", ha="center", va="bottom")
        matrix.plot([left + 0.013, left + 0.487], [1.188, 1.188], transform=matrix.transAxes,
                     linewidth=0.47, color="#9BA2AA", clip_on=False)
    for col, caption in enumerate(("Within\ndomain", "Domain ×\nblock") * 2):
        matrix.text((col + 0.5) / 4, 1.022, caption, transform=matrix.transAxes,
                    fontsize=6.6, ha="center", va="bottom", linespacing=1.0)
    method_labels = matrix.get_yaxis_transform()
    matrix.scatter(np.full(len(methods), -0.041), rows, transform=method_labels,
                   s=10, color=list(METHODS.values()), linewidths=0, clip_on=False)
    for value, name in zip(rows, methods):
        matrix.text(-0.075, value, name, transform=method_labels, fontsize=7.0, ha="right", va="center", clip_on=False)

    correlation = agreement.set_index("method").loc[methods, "spearman_rep3_rep4"].to_numpy()
    for value, y, color in zip(correlation, rows, METHODS.values()):
        ranks.hlines(y, 0, value, color=color, linewidth=1.15)
        ranks.plot(value, y, color=color, marker="o", markersize=4.2, linestyle="none")
        ranks.text(value + 0.037, y, f"{value:.2f}", fontsize=7.2, va="center", ha="left")
    ticks = np.arange(-1 if (correlation < 0).any() else 0, 1.02, 0.25)
    ranks.set_xlim(ticks[0], 1.075)
    ranks.set_ylim(len(methods), 0)
    ranks.set_yticks([])
    ranks.set_xticks(ticks, labels=[f"{value:g}" for value in ticks])
    ranks.set_xlabel("Spearman’s ρ", fontsize=7, labelpad=3)
    ranks.tick_params(axis="x", labelsize=6.5, length=2.2, pad=1.6, width=0.5)
    ranks.spines["left"].set_visible(False)
    ranks.spines["bottom"].set_linewidth(0.55)
    ranks.axvline(0, color="#BAC2C7", linewidth=0.55, zorder=0)

    pos1, pos2 = matrix.get_position(), ranks.get_position()
    fig.text(0.049, 0.453, "c", fontsize=8, fontweight="bold", va="center")
    fig.text(pos2.x0 - 0.022, 0.453, "d", fontsize=8, fontweight="bold", va="center")
    fig.text((pos1.x0 + pos1.x1) / 2, 0.453, "Candidate pairs with BH q < 0.05",
             fontsize=9, fontweight="semibold", ha="center", va="center")
    fig.text((pos2.x0 + pos2.x1) / 2, 0.453, "Cross-section rank agreement",
             fontsize=9, fontweight="semibold", ha="center", va="center")
    fig.text((pos2.x0 + pos2.x1) / 2, 0.418, "180 common candidate pairs",
             fontsize=7, ha="center", va="center")


def plot(output, frozen=None):
    if frozen is None:
        spots, scores, counts, agreement, observed = read_figure_data()
    else:
        spots, scores, counts, agreement, observed = (
            pd.read_csv(frozen / f"Fig5_{name}.csv")
            for name in ("spot_coordinates", "candidate_statistics", "permutation_summary", "rank_agreement", "observed_scores")
        )
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "legend.frameon": False})
    fig = plt.figure(figsize=(FIGURE_WIDTH_INCHES, 118 / 25.4))
    draw_tissues(fig, spots)
    draw_comparison(fig, counts, agreement)
    output.mkdir(parents=True, exist_ok=True)
    spots.to_csv(output / "Fig5_spot_coordinates.csv", index=False, encoding="utf-8-sig")
    scores.to_csv(output / "Fig5_candidate_statistics.csv", index=False, encoding="utf-8-sig")
    observed.to_csv(output / "Fig5_observed_scores.csv", index=False, encoding="utf-8-sig")
    counts.to_csv(output / "Fig5_permutation_summary.csv", index=False, encoding="utf-8-sig")
    agreement.to_csv(output / "Fig5_rank_agreement.csv", index=False, encoding="utf-8-sig")
    (output / "Fig5_caption.txt").write_text(CAPTION, encoding="utf-8")
    prefix = output / "Fig5_maize_raw_counts"
    fig.savefig(prefix.with_suffix(".pdf"))
    fig.savefig(prefix.with_suffix(".svg"))
    fig.savefig(prefix.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(prefix.with_suffix(".png"), dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DIRECTORY.parents[1] / "output" / "R2_comparative_revision" / "Fig5")
    args = parser.parse_args()
    plot(args.output)
