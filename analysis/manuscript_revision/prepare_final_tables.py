"""Assemble the comparative revision tables from the frozen benchmark records."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


BENCHMARK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK))
from plot_unmasked_comparison import METHOD_COLORS, METHOD_LABELS
from plot_fig5_maize import ARCHIVE, METHODS as MAIZE_METHODS


METHODS = [METHOD_LABELS.get(method, method) for method in METHOD_COLORS]
DESIGNS = {"original": "A", "alternative": "B"}
MAIN_TASK = "TRUE_vs_non_TRUE"
HARD_TASK = "TRUE_vs_CONFOUNDER"
BASELINE = "Proximity-weighted expression"
PAIR = ["pair_id", "ligand", "receptor"]
GROUP = ["design", "task", "method"]


def top5_recall(group):
    boundary = group["score"].nlargest(5).min()
    above = group["score"].gt(boundary)
    tied = group["score"].eq(boundary)
    positive = group["label"].eq("TRUE")
    hits = (above & positive).sum() + (5 - above.sum()) * (tied & positive).sum() / tied.sum()
    return hits / positive.sum()


def main_table(figure_source, source):
    plotted = pd.read_csv(figure_source / "Fig2/Fig2_benchmark_replicates.csv")
    archived = pd.read_csv(BENCHMARK / "commot/combined/unmasked_comparison_summary.csv")
    archived["method"] = archived["method"].replace(METHOD_LABELS)
    expected = pd.MultiIndex.from_product([DESIGNS, [MAIN_TASK, HARD_TASK], METHODS], names=GROUP)
    if len(archived) != 28 or archived.duplicated(GROUP).any() or set(archived["method"]) != set(METHODS):
        raise ValueError("The unmasked archive does not contain the full seven-method comparison.")
    archived = archived.set_index(GROUP).loc[expected]
    if not archived["n_expression_realizations"].eq(10).all():
        raise ValueError("Each table group must have ten realizations.")
    observed = plotted.groupby(GROUP)[["AUROC", "AP"]].agg(["mean", "std"]).loc[expected]
    for metric in ("AUROC", "AP"):
        for statistic, suffix in (("mean", "mean"), ("std", "sd")):
            np.testing.assert_allclose(archived[f"{metric}_{suffix}"], observed[(metric, statistic)], atol=1e-12, rtol=0)
    baseline_ids = ["design", "task", "replicate"]
    reference_scores = plotted.loc[plotted["method"].eq(BASELINE), baseline_ids + ["AUROC"]].rename(
        columns={"AUROC": "reference_AUROC"})
    per_realization = plotted.merge(reference_scores, on=baseline_ids, validate="many_to_one")
    per_realization["paired_delta_AUROC"] = per_realization["AUROC"] - per_realization["reference_AUROC"]
    np.testing.assert_allclose(archived["paired_AUROC_difference_mean"],
                               per_realization.groupby(GROUP)["paired_delta_AUROC"].mean().loc[expected], atol=1e-12, rtol=0)
    candidate_scores = pd.read_csv(BENCHMARK / "dropout_extended/candidate_scores_all.csv").query("dropout_pct == 0")
    candidate_scores["method"] = candidate_scores["method"].replace(METHOD_LABELS)
    recalls = []
    for keys, candidates in candidate_scores.groupby(["design", "method", "replicate"]):
        for task, panel in ((MAIN_TASK, candidates), (HARD_TASK, candidates.loc[candidates["label"].ne("RANDOM")])):
            recalls.append((*keys, task, top5_recall(panel)))
    recalls = pd.DataFrame(recalls, columns=["design", "method", "replicate", "task", "Recall_at_5"])
    per_realization = per_realization.merge(recalls, on=[*GROUP, "replicate"], validate="one_to_one")
    if len(per_realization) != len(plotted) or len(recalls) != len(plotted):
        raise ValueError("Recall and figure data do not share the same design, realization and method keys.")
    recall_summary = recalls.groupby(GROUP)["Recall_at_5"].agg(["mean", "std"]).loc[expected]
    data = archived.assign(Recall_5_mean=recall_summary["mean"], Recall_5_sd=recall_summary["std"], paired_reference=BASELINE)
    data.reset_index().to_csv(source / "Table1_summary.csv", index=False)
    per_realization.to_csv(source / "Table1_realizations.csv", index=False)
    return data.reset_index()


def method_table():
    fields = ["Method", "Version or implementation", "Spatial settings and candidate score", "Main figures", "Fig. S2"]
    graph = ("The directed six-nearest-neighbor weights are 1 / (1 + d / m), where d is the spot-to-neighbor distance "
             "and m is the median distance to that spot's six neighbors. The graph excludes self-edges and is symmetrized by averaging.")
    content = [
        ["SpatialDM", "0.3.1", "Global z score on a radial basis graph with zero diagonal and cutoff 0.1. "
         "Length scale was twice the median nearest-neighbor distance in simulation and 100 coordinate units in maize."],
        ["Bivariate Moran’s I", "Benchmark implementation", "Globally centred, unit-norm gene profiles on the weighted spatial graph. " + graph],
        [BASELINE, "Benchmark implementation", "Weighted mean of ligand–receptor expression products on the same six-nearest-neighbor graph. " + graph],
        ["Expression product", "Benchmark implementation", "Mean of the ligand–receptor expression product across "
         "matched expression profiles within individual spots."],
        ["PlantCellChat", "0.0.9, commit d730afde", "Fixed candidate list bypassed the native expression screening. "
         "Kh = 0.5, n = 1, k.neighbors = 5, n.distance = 10. Mean spatial probability over ordered distinct spots."],
        ["PlantCCC", "Commit ec019312", "Fixed directed candidate graph. Distance cutoff 3.5 times median "
         "nearest-neighbor spacing, within-gene nonzero percentile gate 0.60, 50 PCs of 1,000 genes. "
         "Mean of the highest 20% of rescaled final-layer raw attention. A pair with zero graph edges received zero."],
        ["COMMOT", "0.0.3", "Distance cutoff 3.5 times median nearest-neighbor spacing, smoothing and heteromeric "
         "complexes disabled. Sum of transport mass between distinct spots, based on the four transport components "
         "with release defaults."],
    ]
    data = [entry + ["Figs. 2–6" if entry[0] in MAIZE_METHODS else "Figs. 2–4",
                     "Included" if entry[0] in METHODS[:4] else "Outside scope"] for entry in content]
    return pd.DataFrame(data, columns=fields)


def simulation_candidates(original, alt_benchmark):
    fields = ["pair_id", "label", "ligand", "ligand_symbol", "receptor", "receptor_symbol"]
    a = pd.read_csv(original)
    b = pd.read_csv(alt_benchmark / "common/candidate_catalogue_for_supplement.csv")
    left = a[fields].assign(design="A", identity_origin="PlantCCC simulation catalogue", matched_true_id=None,
                            spatial_regime=(a["ligand_tissue"] + " to " + a["receptor_tissue"]).fillna("Unspecified"),
                            reference="10.1007/s11103-026-01758-y")
    right = b[[*fields, "identity_origin", "matched_true_id", "spatial_regime", "reference"]].assign(design="B")
    result = pd.concat([left, right], ignore_index=True)
    counts = result.groupby(["design", "label"]).size()
    if counts.to_list() != [5, 5, 5, 10, 10, 10] or result.duplicated(["design", *PAIR]).any():
        raise ValueError("Incorrect simulated candidate composition.")
    columns = ["design", *fields, "identity_origin", "matched_true_id", "spatial_regime", "reference"]
    headers = ["Design", "Pair ID", "Class", "Ligand gene", "Ligand label", "Receptor gene", "Receptor label",
               "Identity origin", "Matched TRUE ID", "Tissue route or spatial regime", "Identity reference"]
    result = result[columns]
    result.columns = headers
    return result


def maize_candidates(catalogue_root, source):
    final = pd.read_csv(catalogue_root / "PlantPhoneDB_rebuilt_shared_rep3_rep4.csv")[PAIR]
    mapping = pd.read_csv(catalogue_root / "PlantPhoneDB_zma_pair_mapping_audit.csv")
    current = mapping.loc[mapping["retained"]].rename(columns={"Ligand_B73v5": "ligand", "Receptor_B73v5": "receptor"})
    retained_mapping = current.merge(final, on=["ligand", "receptor"], validate="many_to_one")
    retained_mapping.to_csv(source / "TableS3_accession_mapping.csv", index=False)
    by_pair = retained_mapping.groupby(PAIR).agg(
        Ligand_UniProt=("Ligand_UniProt", lambda rows: ", ".join(sorted(set(rows)))),
        Receptor_UniProt=("Receptor_UniProt", lambda rows: ", ".join(sorted(set(rows)))),
    ).reset_index()
    if set(retained_mapping["source"]) != {"orthologs"}:
        raise ValueError("The retained maize candidates contain an unexpected evidence class.")
    result = final.merge(by_pair, on=PAIR, validate="one_to_one")
    endpoints = ["ligand_detected_spots", "receptor_detected_spots"]
    for section in ("rep3", "rep4"):
        qc = pd.read_csv(ARCHIVE / f"{section}_domain_raw_B9999/candidate_qc.csv")
        result = result.merge(qc[PAIR + endpoints].rename(columns={name: f"{section}_{name}" for name in endpoints}),
                              on=PAIR, validate="one_to_one")
        if (result[[f"{section}_{name}" for name in endpoints]] < 10).any().any():
            raise ValueError(f"{section} has an ineligible pair.")
    if len(result) != 180 or not result["pair_id"].is_unique:
        raise ValueError("The maize table must contain the 180 shared directed pairs.")
    result["Evidence class"] = "Orthology-derived candidate"
    result.columns = ["Pair ID", "Ligand B73 v5", "Receptor B73 v5", "Ligand UniProt accessions", "Receptor UniProt accessions",
                      "rep3 ligand spots", "rep3 receptor spots", "rep4 ligand spots", "rep4 receptor spots", "Evidence class"]
    return result


def matrix(data):
    return {"headers": data.columns.tolist(), "rows": json.loads(data.to_json(orient="values", double_precision=15))}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--figure-source", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--alt-benchmark", type=Path, required=True)
    parser.add_argument("--original-catalogue", type=Path, required=True)
    parser.add_argument("--maize-catalogue", type=Path, required=True)
    args = parser.parse_args()
    args.source.mkdir(parents=True, exist_ok=True)
    data = main_table(args.figure_source, args.source)
    payload = {"main": matrix(data), "methods": matrix(method_table()),
               "simulation": matrix(simulation_candidates(args.original_catalogue, args.alt_benchmark)),
               "maize": matrix(maize_candidates(args.maize_catalogue, args.source)),
               "method_order": METHODS, "designs": DESIGNS, "base": BASELINE, "tasks": [MAIN_TASK, HARD_TASK]}
    args.payload.parent.mkdir(parents=True, exist_ok=True)
    args.payload.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
