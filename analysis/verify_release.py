"""Recalculate the manuscript summaries from archived candidate scores."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.stats.multitest import multipletests

from plot_unmasked_comparison import METHOD_LABELS


DATA = Path(__file__).resolve().parents[1] / "data"
METRICS = ["AUROC", "AP"]
PAIR = ["pair_id", "ligand", "receptor"]
BASELINE = "Proximity-weighted expression"
TASKS = {"TRUE_vs_non_TRUE": "TRUE versus non-TRUE",
         "TRUE_vs_CONFOUNDER": "TRUE versus CONFOUNDER"}


def compare(actual, expected, keys, values, atol=1e-12):
    left = actual.set_index(keys).sort_index()
    right = expected.set_index(keys).sort_index()
    if not left.index.is_unique or not right.index.is_unique:
        raise ValueError(f"Duplicate rows for {keys}")
    pd.testing.assert_index_equal(left.index, right.index)
    np.testing.assert_allclose(left[values], right[values], rtol=0, atol=atol)


def metrics_from_scores(scores, condition, coupling=False):
    records = []
    for keys, values in scores.groupby(condition, sort=False):
        for task, title in TASKS.items():
            if task == "TRUE_vs_CONFOUNDER":
                panel = values.loc[values.label.ne("RANDOM")]
            else:
                panel = values
            positives = panel.label.eq("TRUE")
            boundary = panel.score.nlargest(5).min()
            above = panel.score.gt(boundary)
            ties = panel.score.eq(boundary)
            hits = (above & positives).sum() + (5 - above.sum()) * (ties & positives).sum() / ties.sum()
            records.append({
                **dict(zip(condition, keys)),
                "task": title if coupling else task,
                "AUROC": roc_auc_score(positives, panel.score),
                "AP": average_precision_score(positives, panel.score),
                "Recall_at_5": hits / positives.sum(),
                "candidates": len(panel),
                "positives": int(positives.sum()),
            })
    return pd.DataFrame(records)


def verify_simulation(read, verification):
    masked = pd.read_csv(verification / "simulation_masking_candidate_scores.csv")
    coupled = pd.read_csv(verification / "simulation_coupling_candidate_scores.csv")
    for table in (masked, coupled):
        table["method"] = table.method.replace(METHOD_LABELS)
    by = ["design", "method", "replicate"]
    metrics = metrics_from_scores(masked, [*by, "dropout_pct"])
    coupling = metrics_from_scores(coupled, ["rho", "method", "replicate"], coupling=True)
    fig3 = read("Fig3_dropout_replicates")
    fig4 = read("Fig4_coupling_replicates")
    fig2 = read("Fig2_benchmark_replicates")
    unmasked = metrics.loc[metrics.dropout_pct.eq(0)]
    compare(metrics, fig3, [*by, "task", "dropout_pct"], [*METRICS, "candidates", "positives"])
    compare(coupling, fig4, ["rho", "method", "replicate", "task"], METRICS)
    compare(unmasked, fig2, [*by, "task"], METRICS)
    fig2_group = ["design", "method", "task"]
    baseline = unmasked.loc[unmasked.method.eq(BASELINE), ["design", "task", "replicate", "AUROC"]]
    paired = unmasked.merge(baseline.rename(columns={"AUROC": "reference_AUROC"}),
                            on=["design", "task", "replicate"], validate="many_to_one")
    paired["paired_delta_AUROC"] = paired.AUROC - paired.reference_AUROC
    compare(paired, read("Table1_realizations"), [*by, "task"],
            [*METRICS, "reference_AUROC", "paired_delta_AUROC", "Recall_at_5"])

    # The original bootstrap traversed groups in the implementation-name order.
    names = {display: implementation for implementation, display in METHOD_LABELS.items()}
    paired["implementation"] = paired.method.replace(names)
    rng = np.random.default_rng(2026120210)
    bootstrap = []
    for (design, task, _), g in paired.groupby(["design", "task", "implementation"], sort=True):
        g = g.sort_values("replicate")
        draws = rng.integers(0, len(g), size=(10_000, len(g)))
        difference = g.paired_delta_AUROC.to_numpy()
        low, high = np.quantile(difference[draws].mean(axis=1), [0.025, 0.975])
        bootstrap.append({
            "design": design, "task": task, "method": g.method.iat[0],
            "n_expression_realizations": len(g),
            "AUROC_mean": g.AUROC.mean(), "AUROC_sd": g.AUROC.std(),
            "AP_mean": g.AP.mean(), "AP_sd": g.AP.std(),
            "Recall_5_mean": g.Recall_at_5.mean(), "Recall_5_sd": g.Recall_at_5.std(),
            "paired_AUROC_difference_mean": difference.mean(),
            "conditional_bootstrap_95_lower": low, "conditional_bootstrap_95_upper": high,
        })
    table = pd.DataFrame(bootstrap)
    compare(table, read("Table1_summary"), fig2_group,
            [c for c in table.columns if c not in fig2_group])
    print(f"Simulation verified: {len(fig2)} unmasked, {len(fig3)} masking, "
          f"{len(fig4)} coupling metrics, and {len(table)} Table 1 summaries.")


def verify_maize(read, verification):
    observed = read("Fig5_observed_scores")
    nulls = read("Fig5_candidate_statistics")
    inputs = read("Fig6_candidate_score_pairs")
    fig5_summary = read("Fig5_permutation_summary")
    fig6_summary = read("Fig6_raw_imputed_source")
    spot_summary = read("Fig5_spot_coordinates").groupby("section").retained.sum().to_dict()
    if spot_summary != {"rep3": 7066, "rep4": 8984}:
        raise ValueError(f"Unexpected fixed cohort: {spot_summary}")
    for _, group in nulls.groupby(["section", "reference", "method"]):
        np.testing.assert_allclose(multipletests(group.empirical_P, method="fdr_bh")[1],
                                   group.BH_within_method, rtol=0, atol=1e-12)
    count = nulls.assign(significant=nulls.BH_within_method.lt(0.05)).groupby(
        ["section", "reference", "method"], as_index=False).agg(
            passing_pairs=("significant", "sum"), tested_pairs=("pair_id", "size"))
    compare(count, fig5_summary, ["section", "reference", "method"], ["passing_pairs", "tested_pairs"])
    keys = ["section", "method", *PAIR]
    blocked = nulls.loc[nulls.reference.eq("domain_block")]
    compare(blocked, inputs.rename(columns={
        "empirical_P_raw": "empirical_P", "observed_score_raw": "observed_score",
        "BH_within_method_raw": "BH_within_method",
    }), keys, ["observed_score", "empirical_P", "BH_within_method"])
    rank_checks = []
    for method, group in observed.groupby("method"):
        scores = group.pivot(index=PAIR, columns="section", values="observed_rank")
        rank_checks.append({"method": method, "spearman_rep3_rep4": spearmanr(scores.rep3, scores.rep4).statistic})
    # Exported score and rank ties can differ at machine precision.
    compare(pd.DataFrame(rank_checks), read("Fig5_rank_agreement"), ["method"], ["spearman_rep3_rep4"], atol=1e-5)
    input_checks = []
    for (section, method), group in inputs.groupby(["section", "method"]):
        for expression in ("raw", "imputed"):
            q = multipletests(group[f"empirical_P_{expression}"], method="fdr_bh")[1]
            np.testing.assert_allclose(q, group[f"BH_within_method_{expression}"], rtol=0, atol=1e-12)
        input_checks.append({
            "section": section, "method": method, "pairs": len(group),
            "BH_below_0_05_raw": group.BH_within_method_raw.lt(0.05).sum(),
            "BH_below_0_05_imputed": group.BH_within_method_imputed.lt(0.05).sum(),
            "raw_vs_imputed_spearman": spearmanr(group.observed_rank_raw, group.observed_rank_imputed).statistic,
        })
    input_checks = pd.DataFrame(input_checks)
    compare(input_checks, fig6_summary, ["section", "method"],
            ["pairs", "BH_below_0_05_raw", "BH_below_0_05_imputed"])
    compare(input_checks, fig6_summary, ["section", "method"], ["raw_vs_imputed_spearman"], atol=1e-5)
    print(f"Maize verified: {len(nulls)} raw permutation results and {len(inputs)} matched input pairs.")

    features = pd.read_csv(verification / "maize_pair_expression_features.csv")
    joined = observed.merge(features, on=["section", *PAIR], how="left", validate="many_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("Maize expression features failed the exact gene and candidate join.")
    rows = []
    for (section, method), group in joined.groupby(["section", "method"]):
        if len(group) != 180 or not group.pair_id.is_unique:
            raise ValueError(f"Incomplete candidate count for {section}, {method}")
        rows.append({
            "section": section,
            "method": method,
            "n_candidates": len(group),
            "spearman_detection": spearmanr(group.observed_score, group.min_detected_fraction).statistic,
            "spearman_abundance": spearmanr(group.observed_score, group.gmean_endpoint_mean_log_normalized).statistic,
        })
    return pd.DataFrame(rows)


def run(source, verification, abundance_csv):
    with ZipFile(source) as archive:
        def read(stem):
            with archive.open(f"Source_data/{stem}.csv") as member:
                return pd.read_csv(member, float_precision="round_trip")

        verify_simulation(read, verification)
        associations = verify_maize(read, verification)
    print(associations.round(3).to_string(index=False))
    if abundance_csv is not None:
        abundance_csv.parent.mkdir(parents=True, exist_ok=True)
        associations.to_csv(abundance_csv, index=False)


def verify_simulation_archive(path):
    expected = pd.read_csv(DATA / "simulation" / "archived_matrix_sha256.csv")
    with ZipFile(path) as archive:
        for row in expected.itertuples(index=False):
            file = "semisim_plant_svca.h5ad" if row.design == "original" else "counts.h5ad"
            member = f"R2-Simulation-Inputs/{row.design}/replicate_{row.replicate:02d}/{file}"
            with archive.open(member) as matrix:
                fingerprint = sha256(matrix.read()).hexdigest()
            if fingerprint != row.dataset_sha256:
                raise ValueError(f"Frozen matrix differs from the analysis record: {member}")
    print(f"Verified the SHA-256 of all {len(expected)} frozen simulation matrices.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA / "Source_data.zip")
    parser.add_argument("--verification-tables", type=Path, default=DATA / "verification")
    parser.add_argument("--write-associations", type=Path)
    parser.add_argument("--simulation-inputs", type=Path, help="Also verify all frozen simulation matrix hashes.")
    args = parser.parse_args()
    run(args.source, args.verification_tables, args.write_associations)
    if args.simulation_inputs is not None:
        verify_simulation_archive(args.simulation_inputs)
