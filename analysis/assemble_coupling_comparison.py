"""Assemble and verify the seven-method paired coupling comparison."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from run_coupling_control import COUPLING_LEVELS, level_directory
from simulation.plot_dropout import PLANTCELLCHAT, STYLES


PLANTCCC = "PlantCCC (fixed-candidate adapter)"
COMMOT = "COMMOT 0.0.3"
METHODS = {*STYLES, PLANTCELLCHAT, PLANTCCC, COMMOT}
METRIC_KEYS = ["task", "rho", "method", "replicate"]


def read_conditions(root):
    tables = [pd.read_csv(root / "candidate_scores.csv")]
    hashes = pd.read_csv(root / "input_hashes.csv").set_index(["rho", "replicate"])
    for rho in COUPLING_LEVELS:
        level = level_directory(rho)
        inputs = root / "inputs" / level / "alternative"
        labels = pd.read_csv(inputs / "evaluation_labels.csv")
        if labels["label"].value_counts().to_dict() != {"TRUE": 10, "CONFOUNDER": 10, "RANDOM": 10}:
            raise ValueError(f"Unexpected candidate class counts at rho={rho:g}")
        for replicate in range(1, 11):
            stem = f"replicate_{replicate:02d}"
            plantcellchat = pd.read_csv(root / "plantcellchat" / level / f"alternative_{stem}_scores.csv")
            if not plantcellchat["retained"].all() or not plantcellchat["replicate"].eq(stem).all():
                raise ValueError(f"Invalid PlantCellChat result at rho={rho:g}, realization {replicate}")
            plantcellchat = (
                plantcellchat[["candidate_key", "all_distinct_mean"]]
                .rename(columns={"all_distinct_mean": "score"}).assign(method=PLANTCELLCHAT)
                .merge(labels, on="candidate_key", validate="one_to_one")
            )

            transport = pd.read_csv(root / "commot" / level / f"{stem}.csv")
            expected = hashes.loc[(rho, replicate), "expression_sha256"]
            if not (transport["expression_sha256"].eq(expected) & transport["method"].eq(COMMOT)
                    & transport["rho"].eq(rho) & transport["replicate"].eq(replicate)).all():
                raise ValueError(f"Invalid COMMOT result at rho={rho:g}, realization {replicate}")
            transport = transport[["candidate_key", "score", "method"]].merge(
                labels, on="candidate_key", validate="one_to_one",
            )

            model = root / "plantccc" / level / "B" / stem
            checkpoint = model / "checkpoints" / f"B_{replicate:02d}" / "PlantCCC_benchmark.pth.tar"
            if checkpoint.stat().st_size <= 0 or (model / "train.log").stat().st_size <= 0:
                raise ValueError(f"Incomplete PlantCCC training at rho={rho:g}, realization {replicate}")
            graph = pd.read_csv(model / "candidate_scores.csv").assign(method=PLANTCCC)
            for scores in (plantcellchat, transport, graph):
                tables.append(scores[["method", "pair_id", "label", "score"]].assign(rho=rho, replicate=replicate))

    data = pd.concat(tables, ignore_index=True)
    keys = ["rho", "replicate", "method", "pair_id"]
    if data.duplicated(keys).any() or not np.isfinite(data["score"]).all():
        raise ValueError("Expected unique, finite scores for each candidate in each method and condition.")
    return data.sort_values(keys)


def evaluate(data, root):
    baseline = pd.read_csv(root / "replicate_metrics.csv").set_index(METRIC_KEYS).sort_index()
    reference = (
        pd.read_csv(root / "inputs" / level_directory(COUPLING_LEVELS[0]) / "alternative" / "evaluation_labels.csv")
        .set_index("pair_id")["label"].sort_index()
    )
    records = []
    for (rho, replicate), frame in data.groupby(["rho", "replicate"]):
        if set(frame["method"]) != METHODS:
            raise ValueError(f"Missing methods at rho={rho:g}, realization {replicate}")
        for method, scores in frame.groupby("method"):
            if not scores.set_index("pair_id")["label"].sort_index().equals(reference):
                raise ValueError(f"Candidate mismatch for {method}, rho={rho:g}, realization {replicate}")
            for task, block in (
                ("TRUE versus non-TRUE", scores),
                ("TRUE versus CONFOUNDER", scores.loc[scores["label"].ne("RANDOM")]),
            ):
                positive = block["label"].eq("TRUE")
                records.append({"task": task, "rho": rho, "method": method, "replicate": replicate,
                                "AUROC": roc_auc_score(positive, block["score"]),
                                "AUPRC": average_precision_score(positive, block["score"])})

    metrics = pd.DataFrame(records).set_index(METRIC_KEYS).sort_index()
    pd.testing.assert_frame_equal(metrics.loc[baseline.index], baseline, rtol=0, atol=1e-12)
    graph_scores = []
    for rho in COUPLING_LEVELS:
        path = root / "plantccc" / level_directory(rho) / "replicate_metrics.csv"
        graph_scores.append(pd.read_csv(path).assign(rho=rho))
    trained = pd.concat(graph_scores).set_index(METRIC_KEYS)[["AUROC", "AUPRC"]].sort_index()
    evaluated = metrics.loc[metrics.index.get_level_values("method") == PLANTCCC]
    pd.testing.assert_frame_equal(evaluated, trained, rtol=0, atol=1e-12)
    if len(metrics) != 420 or len(data) != 6300:
        raise ValueError("Expected all 30 conditions with seven scored methods and 30 candidates each.")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent / "coupling_extended")
    args = parser.parse_args()
    scored = read_conditions(args.root)
    summary = evaluate(scored, args.root)
    scored.to_csv(args.root / "candidate_scores_all.csv", index=False)
    summary.to_csv(args.root / "replicate_metrics_all.csv")
    print(f"Verified {len(scored):,} candidate scores and {2 * len(summary):,} evaluation values.")
