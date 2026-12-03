"""Verify and assemble the seven-method expression-masking comparison."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from plot_unmasked_comparison import COMMOT, METHOD_COLORS, PLANTCCC, PLANTCELLCHAT
from simulation.run_benchmark import DESIGN_IDS, RATES, TASKS, sha256


DIRECTORY = Path(__file__).resolve().parent
CONDITION = ["design", "dropout_pct", "replicate"]
METRIC_INDEX = ["design", "task", "dropout_pct", "method", "replicate"]
SCORE_COLUMNS = [*CONDITION, "method", "pair_id", "label", "score"]
DESIGNS = {"original": "A", "alternative": "B"}


def load_scores(results):
    masks = pd.read_csv(DIRECTORY / "simulation/results/mask_audit.csv").set_index(CONDITION)
    inputs = DIRECTORY / "plantcellchat" / "inputs"
    labels = {design: pd.read_csv(inputs / design / "evaluation_labels.csv") for design in DESIGNS}
    cellchat_archive = pd.read_csv(DIRECTORY / "plantcellchat/results/candidate_scores.csv")
    if not cellchat_archive["retained"].all():
        raise ValueError("Expected fixed-candidate PlantCellChat scoring throughout.")
    tables = [
        pd.read_csv(DIRECTORY / "simulation/results/candidate_scores.csv")[SCORE_COLUMNS],
        cellchat_archive.rename(columns={"all_distinct_mean": "score"}).assign(method=PLANTCELLCHAT)[SCORE_COLUMNS],
        pd.read_csv(DIRECTORY / "commot/results/candidate_scores.csv").assign(dropout_pct=0)[SCORE_COLUMNS],
    ]
    graph_metrics = []
    for design, letter in DESIGNS.items():
        for rate in RATES:
            graph_path = (results / "plantccc" / f"dropout_{rate:02d}" if rate else DIRECTORY / "plantccc/results")
            for replicate in range(1, 11):
                stem = f"replicate_{replicate:02d}"
                graph = graph_path / letter / stem
                checkpoint = graph / "checkpoints" / f"{letter}_{replicate:02d}" / "PlantCCC_benchmark.pth.tar"
                if checkpoint.stat().st_size <= 0 or (graph / "train.log").stat().st_size <= 0:
                    raise ValueError(f"Missing trained PlantCCC state for {design}, mask {rate}, realization {replicate}")
                ids = {"design": design, "dropout_pct": rate, "replicate": replicate}
                table = pd.read_csv(graph / "candidate_scores.csv").assign(**ids, method=PLANTCCC)
                tables.append(table[SCORE_COLUMNS])
                graph_metrics.append(pd.read_csv(graph / "metrics.csv").assign(**ids))
                if rate:
                    mask = masks.loc[(design, rate, replicate), "mask_sha256"]
                    if (graph / "mask_sha256.txt").read_text().strip() != mask:
                        raise ValueError(f"PlantCCC mask mismatch at {ids}")
                    csv = inputs / design / f"{stem}_dropout_{rate:02d}.csv"
                    transport = pd.read_csv(results / "commot" / design / f"dropout_{rate:02d}" / f"{stem}.csv")
                    if not (transport["expression_sha256"].eq(sha256(csv)) & transport["mask_sha256"].eq(mask)
                            & transport["design"].eq(design) & transport["replicate"].eq(replicate)
                            & transport["dropout_pct"].eq(rate) & transport["method"].eq(COMMOT)).all():
                        raise ValueError(f"COMMOT input provenance mismatch at {ids}")
                    transport = transport.merge(labels[design], on="candidate_key", validate="one_to_one")
                    tables.append(transport[SCORE_COLUMNS])

    scores = pd.concat(tables, ignore_index=True)
    trained = pd.concat(graph_metrics, ignore_index=True).rename(columns={"AUPRC": "AP"})
    trained["task"] = trained["task"].map({
        "TRUE versus non-TRUE": "TRUE_vs_non_TRUE", "TRUE versus CONFOUNDER": "TRUE_vs_CONFOUNDER",
    })
    keys = [*CONDITION, "method", "pair_id"]
    if len(scores) != 15750 or scores.duplicated(keys).any() or not np.isfinite(scores["score"]).all():
        raise ValueError("Expected 15,750 distinct, finite scores across 100 shared input conditions.")
    return scores.sort_values(keys), labels, trained


def evaluate(scores, labels, trained):
    reference = {design: frame.set_index("pair_id")["label"].sort_index() for design, frame in labels.items()}
    new = []
    for (design, rate, rep), frame in scores.groupby(CONDITION):
        if set(frame["method"]) != set(METHOD_COLORS):
            raise ValueError(f"Expected seven methods at {design}, mask {rate}, realization {rep}")
        for method, scored in frame.groupby("method"):
            if not scored.set_index("pair_id")["label"].sort_index().equals(reference[design]):
                raise ValueError(f"Candidate mismatch for {method} at {design}, mask {rate}, realization {rep}")
            for task, classes in TASKS.items():
                selected = scored[scored["label"].isin(classes)]
                positive = selected["label"].eq("TRUE")
                new.append({
                    "design": design, "task": task, "dropout_pct": rate, "replicate": rep, "method": method,
                    "AUROC": roc_auc_score(positive, selected["score"]),
                    "AP": average_precision_score(positive, selected["score"]),
                    "candidates": len(positive), "positives": int(positive.sum()),
                })

    metrics = pd.DataFrame(new).set_index(METRIC_INDEX).sort_index()
    expected = pd.MultiIndex.from_product(
        [DESIGN_IDS, TASKS, RATES, METHOD_COLORS, range(1, 11)], names=METRIC_INDEX,
    ).sort_values()
    if not metrics.index.equals(expected):
        raise ValueError("Incomplete dropout benchmark with missing inputs or duplicate metrics.")
    compare = ["AUROC", "AP"]
    fig2 = pd.read_csv(DIRECTORY / "commot/combined/unmasked_comparison_replicate_scores.csv")
    unmasked = fig2.set_index([key for key in METRIC_INDEX if key != "dropout_pct"])[compare].sort_index()
    pd.testing.assert_frame_equal(metrics.xs(0, level="dropout_pct")[compare], unmasked, rtol=0, atol=1e-12)
    old = pd.concat([
        pd.read_csv(DIRECTORY / "simulation/results/replicate_metrics.csv"),
        pd.read_csv(DIRECTORY / "plantcellchat/results/replicate_metrics.csv").query("method == @PLANTCELLCHAT"),
        trained,
    ], ignore_index=True).set_index(METRIC_INDEX)[compare].sort_index()
    pd.testing.assert_frame_equal(metrics.loc[old.index, compare], old, rtol=0, atol=1e-12)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DIRECTORY / "dropout_extended")
    args = parser.parse_args()
    scores, labels, trained = load_scores(args.root)
    metrics = evaluate(scores, labels, trained)
    scores.to_csv(args.root / "candidate_scores_all.csv", index=False)
    metrics.to_csv(args.root / "replicate_metrics_all.csv")
    print(f"Verified {len(scores):,} candidate scores, {len(metrics):,} evaluations and exact agreement with Fig. 2 at 0%.")
