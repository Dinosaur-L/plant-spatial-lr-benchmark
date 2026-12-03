"""Draw the matched raw and imputed maize expression-input comparison."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from plot_fig5_maize import ARCHIVE, DISPLAY, IDENTITY, METHODS, SECTIONS, confirm_permutation_table
from plot_unmasked_comparison import FIGURE_WIDTH_INCHES, PLANTCELLCHAT


DIRECTORY = Path(__file__).resolve().parent
METHOD_KEYS = tuple(key for key in DISPLAY if key != PLANTCELLCHAT)
PLANTCELLCHAT_PROCESSED = ARCHIVE / "plantcellchat_processed"
PAIR_COLUMNS = [*IDENTITY, "method"]
SCORE_COLUMNS = ["observed_score", "observed_rank", "empirical_P", "BH_within_method"]
MATCHED_FIELDS = (
    "prior_sha256", "spot_reference_sha256", "retained_spots", "retained_pairs", "domains",
    "spatialdm_opts", "knn_graph_undirected_nonzero", "permutations", "seed", "draw_order",
    "block_span_in_coordinate_units", "block_grid_origin", "permutation_seed_and_group_map_sha256",
)

CAPTION = """Fig. 6 Sensitivity of maize candidate ranking and permutation evidence to the expression input.
a, b, Spearman rank correlation between candidate scores from raw counts and published imputed expression for five methods in rep3 and rep4. Both inputs use the same retained spots and 180 directed PlantPhoneDB candidates.
c, d, Counts of candidate pairs with Benjamini–Hochberg q < 0.05 for the same five methods. Hollow circles show raw-count results and bars show imputed-expression results. All methods use 9,999 shared receptor-profile permutations restricted to the intersection of tissue domains and 200-coordinate-unit square blocks. Empirical upper-tail P values use the plus-one correction. Adjustment is applied separately to the 180 candidates within each method, section and expression input. Candidate-paired scores and permutation statistics are provided as source data.
"""


def read_run(section, expression):
    folder = ARCHIVE / f"{section}_domain_blocks200_{expression}_B9999"
    metadata = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    spots = pd.read_csv(folder / "spot_qc.csv").query("retained")[["spot_id", "x", "y", "domain"]].reset_index(drop=True)
    table = pd.read_csv(folder / "candidate_scores.csv")
    if (len(spots) != SECTIONS[section] or metadata["retained_pairs"] != 180 or metadata["permutations"] != 9999
            or metadata["block_span_in_coordinate_units"] != 200 or set(table["method"]) != set(METHOD_KEYS)):
        raise ValueError(f"Unexpected cohort, panel or permutation settings for {section}, {expression}.")
    if len(table) != 720 or table.duplicated(PAIR_COLUMNS).any() or not np.isfinite(table[SCORE_COLUMNS]).all().all():
        raise ValueError(f"Invalid candidate-level records for {section}, {expression}.")
    with np.load(folder / "permutation_scores.npz") as scores:
        observed, null = scores["observed"], scores["null_scores"]
        if not np.isfinite(observed).all() or not np.isfinite(null).all():
            raise ValueError(f"Non-finite archived scores for {section}, {expression}.")
        confirm_permutation_table(table, observed, null, scores["pair_ids"], scores["methods"])
    return table[[*PAIR_COLUMNS, *SCORE_COLUMNS]], spots, metadata


def read_comparison():
    matched, summaries = [], []
    for section, n_spots in SECTIONS.items():
        raw, spots, raw_meta = read_run(section, "raw")
        imputed, imputed_spots, imputed_meta = read_run(section, "processed")
        pd.testing.assert_frame_equal(spots, imputed_spots)
        if any(raw_meta[key] != imputed_meta[key] for key in MATCHED_FIELDS):
            raise ValueError(f"Expression input was not the only change within {section}.")
        raw_chat = ARCHIVE / "plantcellchat_raw"
        raw_pc = pd.read_csv(raw_chat / f"{section}_candidate_scores.csv").query("reference == 'domain_block'")
        map_key = "permutation_seed_and_group_map_sha256"
        raw_chat_protocol = json.loads((raw_chat / f"{section}_protocol.json").read_text(encoding="utf-8"))
        if raw_chat_protocol["map_sha256"]["domain_block"] != raw_meta[map_key]:
            raise ValueError(f"PlantCellChat raw permutation sequence changed in {section}.")
        with np.load(raw_chat / f"{section}_permutation_scores.npz") as check:
            index = list(check["references"]).index("domain_block")
            confirm_permutation_table(raw_pc, check["observed"][:, None], check["null_scores"][index, :, :, None],
                                      check["pair_ids"], [PLANTCELLCHAT])
        imp_pc = pd.read_csv(PLANTCELLCHAT_PROCESSED / f"{section}_processed.csv")
        with np.load(PLANTCELLCHAT_PROCESSED / f"{section}_processed_null.npz") as check:
            if check["map_sha256"].item() != imputed_meta[map_key]:
                raise ValueError(f"PlantCellChat permutation sequence changed in {section}.")
            confirm_permutation_table(imp_pc, check["observed"][:, None], check["null_scores"][:, :, None],
                                      check["pair_ids"], [PLANTCELLCHAT])
        fields = [*PAIR_COLUMNS, *SCORE_COLUMNS]
        raw = pd.concat([raw, raw_pc[fields]], ignore_index=True)
        imputed = pd.concat([imputed, imp_pc[fields]], ignore_index=True)
        paired = raw.merge(imputed, on=PAIR_COLUMNS, suffixes=("_raw", "_imputed"), validate="one_to_one")
        if len(paired) != len(raw) or len(paired) != len(imputed):
            raise ValueError(f"Candidate or method mismatch in {section}.")
        paired_scores = [f"{field}_{expression}" for field in SCORE_COLUMNS for expression in ("raw", "imputed")]
        if set(paired["method"]) != set(DISPLAY) or not np.isfinite(paired[paired_scores]).all().all():
            raise ValueError(f"Expected complete scores and permutation results for five methods in {section}.")
        matched.append(paired.assign(section=section))
        for key, scores in paired.groupby("method"):
            x, y = scores["observed_score_raw"], scores["observed_score_imputed"]
            pass_raw = scores["BH_within_method_raw"].lt(0.05)
            pass_imputed = scores["BH_within_method_imputed"].lt(0.05)
            summaries.append({
                "section": section, "method": key, "pairs": len(scores), "retained_spots": n_spots,
                "null_evaluated": True, "permutations": raw_meta["permutations"],
                "block_span": raw_meta["block_span_in_coordinate_units"],
                "raw_vs_imputed_spearman": x.corr(y, method="spearman"),
                "shared_top20_with_ties": int((x.ge(x.nlargest(20).min()) & y.ge(y.nlargest(20).min())).sum()),
                "BH_below_0_05_raw": int(pass_raw.sum()),
                "BH_below_0_05_imputed": int(pass_imputed.sum()),
                "BH_below_0_05_both": int((pass_raw & pass_imputed).sum()),
            })
    data = pd.concat(matched, ignore_index=True)
    panel = data[IDENTITY].drop_duplicates()
    summary = pd.DataFrame(summaries)
    if (len(panel) != 180 or not panel["pair_id"].is_unique or len(summary) != len(SECTIONS) * len(METHODS)
            or not summary["pairs"].eq(180).all()):
        raise ValueError("Expected the same 180 candidates for each of five methods in both sections.")
    if not summary["raw_vs_imputed_spearman"].between(-1, 1).all():
        raise ValueError("All five methods require finite input rank correlations.")
    archived = pd.read_csv(ARCHIVE / "matched_raw_processed_by_section.csv").query("null == 'domain_blocks200'")
    archived = archived.rename(columns={"raw_vs_processed_spearman": "raw_vs_imputed_spearman",
                                       "BH_below_0_05_processed": "BH_below_0_05_imputed"})
    compare = ["raw_vs_imputed_spearman", "shared_top20_with_ties", "BH_below_0_05_raw",
               "BH_below_0_05_imputed", "BH_below_0_05_both"]
    keys = ["section", "method"]
    pd.testing.assert_frame_equal(summary.loc[summary["method"].isin(METHOD_KEYS)].set_index(keys)[compare].sort_index(),
                                  archived.set_index(keys)[compare].sort_index(), rtol=0, atol=1e-12, check_dtype=False)
    order = pd.MultiIndex.from_product([SECTIONS, METHODS], names=keys)
    summary = summary.replace({"method": DISPLAY}).set_index(keys).loc[order].reset_index()
    return data.replace({"method": DISPLAY}), summary


def draw(output, frozen=None):
    if frozen is None:
        data, summary = read_comparison()
    else:
        data = pd.read_csv(frozen / "Fig6_candidate_score_pairs.csv")
        summary = pd.read_csv(frozen / "Fig6_raw_imputed_source.csv")
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False})
    fig, axes = plt.subplots(2, 2, figsize=(FIGURE_WIDTH_INCHES, 108 / 25.4))
    fig.subplots_adjust(left=0.25, right=0.969, top=0.866, bottom=0.231, wspace=0.20, hspace=0.47)
    methods = list(METHODS)
    colors = list(METHODS.values())
    y = np.arange(len(methods)) + 0.5
    rho_min = -1.0 if summary["raw_vs_imputed_spearman"].lt(0).any() else 0.0
    rho_ticks = np.linspace(rho_min, 1.0, 5)
    max_count = max(25, int(np.ceil(summary[["BH_below_0_05_raw", "BH_below_0_05_imputed"]].max().max() / 25) * 25))

    for col, section in enumerate(SECTIONS):
        row = summary.loc[summary["section"].eq(section)].set_index("method").loc[methods]
        agreement, counts = axes[0, col], axes[1, col]
        panel = agreement.get_position()
        fig.text((panel.x0 + panel.x1) / 2, 0.950, section, fontsize=9, fontweight="semibold", ha="center", va="center")
        fig.add_artist(Line2D([panel.x0, panel.x1], [0.917, 0.917], transform=fig.transFigure,
                              color="#A8B1B8", linewidth=0.54))
        for r, ax in enumerate((agreement, counts)):
            ax.set_ylim(len(methods), 0)
            ax.set_yticks([])
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#E2E6E9", linewidth=0.55)
            ax.spines["bottom"].set_linewidth(0.60)
            ax.tick_params(axis="x", labelsize=6.6, length=2.3, width=0.55, pad=2)
            ax.text(-0.04, 1.034, "abcd"[2 * r + col], transform=ax.transAxes,
                    fontsize=8, fontweight="bold", va="bottom", clip_on=False)
            if col == 0:
                label_position = ax.get_yaxis_transform()
                ax.scatter(np.full(len(methods), -0.040), y, transform=label_position,
                           s=9.5, c=colors, linewidths=0, clip_on=False)
                for pos, method in zip(y, methods):
                    ax.text(-0.075, pos, method, transform=label_position,
                            fontsize=6.9, ha="right", va="center", clip_on=False)

        agreement.set_xlim(rho_min - 0.02, 1.055)
        agreement.set_xticks(rho_ticks, labels=[f"{value:g}" for value in rho_ticks])
        rho = row["raw_vs_imputed_spearman"].to_numpy()
        agreement.scatter(rho, y, s=22, c=colors, linewidths=0, zorder=3)
        for value, pos in zip(rho, y):
            offset = -0.035 if value > 0.90 else 0.035
            agreement.text(value + offset, pos, f"{value:.2f}", fontsize=7, va="center",
                           ha="right" if offset < 0 else "left")

        raw = row["BH_below_0_05_raw"].to_numpy(int)
        imputed = row["BH_below_0_05_imputed"].to_numpy(int)
        counts.set_xlim(-0.038 * max_count, 1.05 * max_count)
        counts.set_xticks(np.linspace(0, max_count, 5))
        counts.barh(y, imputed, height=0.49, color=colors, alpha=0.91, zorder=2)
        counts.scatter(raw, y, s=23, facecolors="white", edgecolors="#455463", linewidths=0.85, zorder=3)
        for value, pos in zip(imputed, y):
            counts.text(value + 0.023 * max_count, pos, f"{value:d}", fontsize=7, va="center")

    center = (fig.subplotpars.left + fig.subplotpars.right) / 2
    fig.text(center, 0.546, "Raw vs imputed Spearman’s ρ", ha="center", va="center", fontsize=7.3)
    fig.text(center, 0.145, "Candidate pairs with BH q < 0.05", ha="center", va="center", fontsize=7.3)
    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=4.4, markerfacecolor="white",
               markeredgecolor="#455463", label="Raw counts"),
        Patch(facecolor="#667782", label="Published imputed expression"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(center, 0.038), ncols=2,
               handlelength=1.1, handletextpad=0.45, columnspacing=1.65)

    output.mkdir(parents=True, exist_ok=True)
    data.to_csv(output / "Fig6_candidate_score_pairs.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output / "Fig6_raw_imputed_source.csv", index=False, encoding="utf-8-sig")
    (output / "Fig6_caption.txt").write_text(CAPTION, encoding="utf-8")
    prefix = output / "Fig6_raw_vs_imputed"
    fig.savefig(prefix.with_suffix(".pdf"))
    fig.savefig(prefix.with_suffix(".svg"))
    fig.savefig(prefix.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(prefix.with_suffix(".png"), dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DIRECTORY.parents[1] / "output" / "R2_comparative_revision" / "Fig6")
    args = parser.parse_args()
    draw(args.output)
