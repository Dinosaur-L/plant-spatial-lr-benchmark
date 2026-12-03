"""Check same-panel maize runs and compare raw candidate ranks between sections."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from statsmodels.stats.multitest import multipletests


SECTIONS = ("rep3", "rep4")
NULLS = ("domain", "domain_blocks200")


def adjust_bh(values):
    return multipletests(values, method="fdr_bh")[1]


def read_and_verify(path, expected_pair_ids):
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    table = pd.read_csv(path / "candidate_scores.csv")
    spots = pd.read_csv(path / "spot_qc.csv").query("retained")
    with np.load(path / "permutation_scores.npz", allow_pickle=False) as archive:
        ids = archive["pair_ids"]
        methods = archive["methods"]
        observed = archive["observed"]
        reference = archive["null_scores"]
    n_pairs = len(expected_pair_ids)
    n_permutations = summary["permutations"]
    if not np.array_equal(ids, expected_pair_ids) or summary["retained_pairs"] != n_pairs:
        raise ValueError(f"Candidate mismatch in {path}")
    if n_permutations != 9999 or reference.shape != (n_permutations, n_pairs, len(methods)):
        raise ValueError(f"Unexpected permutation matrix in {path}")
    if not np.isfinite(reference).all() or not np.isfinite(observed).all():
        raise ValueError(f"Non-finite scores in {path}")
    if len(spots) != summary["retained_spots"]:
        raise ValueError(f"Unexpected retained spot count in {path}")
    counts = []
    for column, method in enumerate(methods):
        scores = table.loc[table.method == method].set_index("pair_id").loc[ids]
        null = reference[:, :, column]
        point = observed[:, column]
        p = (1 + (null >= point[None, :] - 1e-12).sum(axis=0)) / (n_permutations + 1)
        q = adjust_bh(p)
        if not (np.allclose(point, scores.observed_score) and np.allclose(p, scores.empirical_P)
                and np.allclose(q, scores.BH_within_method)):
            raise ValueError(f"Archived permutation results disagree with score CSV for {method} in {path}")
        counts.append({
            "method": method, "spots": len(spots), "tested_pairs": n_pairs,
            "minimum_BH": q.min(), "BH_below_0_05": int((q < 0.05).sum()),
        })
    return table, pd.DataFrame(counts), spots


def top_tied(scores, n):
    cutoff = scores.nlargest(n).min()
    return set(scores.index[scores >= cutoff])


def compare_representations(root):
    checks = (
        "prior_sha256", "spot_reference_sha256", "retained_spots", "retained_pairs",
        "domains", "spatialdm_opts", "knn_graph_undirected_nonzero", "permutation_seed_and_group_map_sha256",
    )
    rows = []
    for section in SECTIONS:
        for strata in NULLS:
            tables = {}
            metadata = {}
            cohort = {}
            for expression in ("raw", "processed"):
                folder = root / f"{section}_{strata}_{expression}_B9999"
                metadata[expression] = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
                tables[expression] = pd.read_csv(folder / "candidate_scores.csv")
                spots = pd.read_csv(folder / "spot_qc.csv").query("retained")
                cohort[expression] = spots[["spot_id", "x", "y", "domain"]].reset_index(drop=True)
            if any(metadata["raw"][key] != metadata["processed"][key] for key in checks):
                raise ValueError(f"Raw and processed run metadata do not match in {section} {strata}")
            if not cohort["raw"].equals(cohort["processed"]):
                raise ValueError(f"Raw and processed spot cohorts do not match in {section} {strata}")
            keys = ["pair_id", "ligand", "receptor", "method"]
            if not tables["raw"][keys].equals(tables["processed"][keys]):
                raise ValueError(f"Raw and processed pair identities do not match in {section} {strata}")
            merged = tables["raw"].merge(tables["processed"], on=keys, suffixes=("_raw", "_processed"),
                                         validate="1:1")
            for method, pairs in merged.groupby("method"):
                pairs = pairs.set_index("pair_id")
                q_raw = pairs.BH_within_method_raw.lt(0.05)
                q_imputed = pairs.BH_within_method_processed.lt(0.05)
                rows.append({
                    "section": section, "null": strata, "method": method, "pairs": len(pairs),
                    "raw_vs_processed_spearman": spearmanr(pairs.observed_score_raw, pairs.observed_score_processed).statistic,
                    "shared_top20_with_ties": len(top_tied(pairs.observed_score_raw, 20)
                                                  & top_tied(pairs.observed_score_processed, 20)),
                    "BH_below_0_05_raw": int(q_raw.sum()), "BH_below_0_05_processed": int(q_imputed.sum()),
                    "BH_below_0_05_both": int((q_raw & q_imputed).sum()),
                })
    comparison = pd.DataFrame(rows)
    comparison.to_csv(root / "matched_raw_processed_by_section.csv", index=False)
    print(comparison.to_string(index=False))


def main(root, panel, expression, distinct_genes):
    full_panel = pd.read_csv(panel)
    expected = full_panel.loc[full_panel.ligand != full_panel.receptor].copy() if distinct_genes else full_panel
    output_stem = f"{expression}_distinct_genes" if distinct_genes else expression
    tables, counts, rankings = [], [], []
    for section in SECTIONS:
        section_runs = {}
        section_spots = {}
        for strata in NULLS:
            path = root / f"{section}_{strata}_{expression}_B9999"
            pairs, count, spots = read_and_verify(path, full_panel.pair_id.to_numpy())
            identifiers = pairs[["pair_id", "ligand", "receptor"]].drop_duplicates()
            if not identifiers.reset_index(drop=True).equals(full_panel[identifiers.columns]):
                raise ValueError(f"Gene identities disagree with the fixed table in {path}")
            if distinct_genes:
                pairs = pairs.loc[pairs.ligand != pairs.receptor].copy()
                by_method = pairs.groupby("method", sort=False)
                pairs["BH_within_method"] = by_method["empirical_P"].transform(
                    lambda values: adjust_bh(values.to_numpy()))
                pairs["observed_rank"] = by_method["observed_score"].rank(ascending=False)
                count = (pairs.assign(BH_below_0_05=pairs.BH_within_method.lt(0.05))
                         .groupby("method", sort=False, as_index=False)
                         .agg(minimum_BH=("BH_within_method", "min"), BH_below_0_05=("BH_below_0_05", "sum"))
                         .assign(tested_pairs=len(expected), spots=len(spots)))
            section_runs[strata] = pairs.pivot(index="pair_id", columns="method", values="observed_score")
            section_spots[strata] = spots[["spot_id", "x", "y", "domain"]].reset_index(drop=True)
            tables.append(pairs.assign(section=section, null=strata, expression=expression))
            counts.append(count.assign(section=section, null=strata, expression=expression))
        if not section_runs[NULLS[0]].equals(section_runs[NULLS[1]]) or not section_spots[NULLS[0]].equals(section_spots[NULLS[1]]):
            raise ValueError(f"Observed scores or coordinates changed with the null in {section}")
        rankings.append(section_runs[NULLS[0]])
    first, second = rankings
    rank_rows = []
    for method in first.columns:
        top_one, top_two = top_tied(first[method], 20), top_tied(second[method], 20)
        rank_rows.append({
            "method": method, "tested_pairs": len(first), "spearman_rep3_rep4": spearmanr(first[method], second[method]).statistic,
            "top20_rep3_with_ties": len(top_one), "top20_rep4_with_ties": len(top_two),
            "shared_top20_with_ties": len(top_one & top_two), "expression": expression,
        })
    counts = pd.concat(counts, ignore_index=True)
    scores = pd.concat(tables, ignore_index=True)
    score_keys = ["pair_id", "method"]
    score_q = scores.pivot(index=score_keys, columns=["section", "null"], values="BH_within_method")
    stable = score_q.loc[score_q.lt(0.05).all(axis=1)]
    stable.columns = [f"BH_{section}_{strata}" for section, strata in stable.columns]
    stable = stable.reset_index().merge(expected[["pair_id", "ligand", "receptor"]], on="pair_id", validate="m:1")
    counts.to_csv(root / f"{output_stem}_method_summary.csv", index=False)
    pd.DataFrame(rank_rows).to_csv(root / f"{output_stem}_rep3_rep4_rank_agreement.csv", index=False)
    stable.to_csv(root / f"{output_stem}_candidates_BH05_in_both_sections_and_nulls.csv", index=False)
    if distinct_genes:
        expected.to_csv(root / "distinct_gene_panel.csv", index=False)
        scores.to_csv(root / f"{output_stem}_candidate_scores.csv", index=False)
    print(counts.to_string(index=False))
    print(pd.DataFrame(rank_rows).to_string(index=False))
    print(f"Pairs passing BH < 0.05 in both sections and both nulls within the same method: {len(stable)}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--expression", choices=("raw", "processed"), default="raw")
    parser.add_argument("--distinct-genes", action="store_true",
                        help="Exclude identical L/R genes and adjust P values within the reduced panel.")
    parser.add_argument("--compare-to-raw", action="store_true",
                        help="Verify shared cohorts and permutation maps, then compare raw and processed data.")
    args = parser.parse_args()
    if args.compare_to_raw and (args.expression != "processed" or args.distinct_genes):
        parser.error("--compare-to-raw requires the same full panel for raw and processed runs")
    main(args.root, args.panel, args.expression, args.distinct_genes)
    if args.compare_to_raw:
        compare_representations(args.root)
