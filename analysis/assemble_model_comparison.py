"""Combine completed unmasked comparisons with design-conditional paired differences."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
BASELINE = "Expression + proximity"
PLANTCELLCHAT = "PlantCellChat spatial (fixed candidates)"
PLANTCCC = "PlantCCC (fixed-candidate adapter)"
KEYS = ["design", "task", "method", "replicate"]


def main(commot=None, output=ROOT):
    simulation = pd.read_csv(ROOT / "simulation/results/replicate_metrics.csv")
    cellchat = pd.read_csv(ROOT / "plantcellchat/results/replicate_metrics.csv")
    plantccc = pd.read_csv(ROOT / "plantccc/results/replicate_metrics.csv").rename(columns={"AUPRC": "AP"})
    plantccc["design"] = plantccc["design"].map({"A": "original", "B": "alternative"})
    plantccc["task"] = plantccc["task"].map({
        "TRUE versus non-TRUE": "TRUE_vs_non_TRUE",
        "TRUE versus CONFOUNDER": "TRUE_vs_CONFOUNDER",
    })
    columns = KEYS + ["AUROC", "AP"]
    inputs = [
        simulation.loc[simulation.dropout_pct == 0, columns],
        cellchat.loc[(cellchat.dropout_pct == 0) & (cellchat.method == PLANTCELLCHAT), columns],
        plantccc[columns],
    ]
    if commot:
        commot_scores = pd.read_csv(commot)[columns]
        if set(commot_scores["method"]) != {"COMMOT 0.0.3"}:
            raise ValueError("Expected COMMOT 0.0.3 for the additional comparison.")
        inputs.append(commot_scores)
    scores = pd.concat(inputs).sort_values(KEYS).reset_index(drop=True)

    if scores.duplicated(KEYS).any() or not scores[columns].notna().all().all():
        raise ValueError("Benchmark inputs contain duplicate or incomplete records")
    n_methods = 7 if commot else 6
    expected = pd.MultiIndex.from_product([
        ["alternative", "original"], ["TRUE_vs_CONFOUNDER", "TRUE_vs_non_TRUE"],
        sorted(scores.method.unique()), range(1, 11),
    ], names=KEYS)
    if scores.method.nunique() != n_methods or not pd.MultiIndex.from_frame(scores[KEYS]).equals(expected):
        raise ValueError(f"Expected {n_methods} complete methods across both designs, both tasks and all ten realizations")

    match_keys = ["design", "task", "replicate"]
    baseline = scores.loc[scores.method == BASELINE, match_keys + ["AUROC", "AP"]].rename(
        columns={"AUROC": "baseline_AUROC", "AP": "baseline_AP"}
    )
    scores = scores.merge(baseline, on=match_keys, validate="many_to_one")
    scores["paired_AUROC_difference"] = scores.AUROC - scores.baseline_AUROC
    scores["paired_AP_difference"] = scores.AP - scores.baseline_AP

    rng = np.random.default_rng(2026120210)
    rows = []
    for (design, task, method), group in scores.groupby(["design", "task", "method"], sort=True):
        if len(group) != 10:
            raise ValueError(f"Incomplete benchmark for {design}, {task}, {method}")
        indices = rng.integers(0, len(group), size=(10_000, len(group)))
        differences = group.paired_AUROC_difference.to_numpy()
        paired_bootstrap = differences[indices].mean(axis=1)
        low, high = np.quantile(paired_bootstrap, [0.025, 0.975])
        rows.append({
            "design": design,
            "task": task,
            "method": method,
            "n_expression_realizations": len(group),
            "AUROC_mean": group.AUROC.mean(),
            "AUROC_sd": group.AUROC.std(),
            "AP_mean": group.AP.mean(),
            "AP_sd": group.AP.std(),
            "paired_reference": BASELINE,
            "paired_AUROC_difference_mean": differences.mean(),
            "conditional_bootstrap_95_lower": low,
            "conditional_bootstrap_95_upper": high,
        })
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "unmasked_comparison_summary.csv", index=False)
    scores.to_csv(output / "unmasked_comparison_replicate_scores.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commot", type=Path, help="Include the completed COMMOT replicate metrics.")
    parser.add_argument("--output", type=Path, default=ROOT)
    options = parser.parse_args()
    main(options.commot, options.output)
