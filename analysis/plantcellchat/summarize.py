"""Join PlantCellChat outputs to held-back labels and summarize benchmark runs."""

import csv
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parent
TASKS = {
    "TRUE_vs_non_TRUE": {"TRUE", "CONFOUNDER", "RANDOM"},
    "TRUE_vs_CONFOUNDER": {"TRUE", "CONFOUNDER"},
}
VARIANTS = {
    "PlantCellChat spatial (fixed candidates)": "all_distinct_mean",
    "PlantCellChat spatial (fixed candidates, local mean)": "native_k5_mean",
    "PlantCellChat spatial (native screening)": "screened_all_distinct_mean",
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    labels = {
        design: {row["candidate_key"]: row for row in read_csv(ROOT / "inputs" / design / "evaluation_labels.csv")}
        for design in ("original", "alternative")
    }
    metrics, scores, coverage = [], [], []
    collected = defaultdict(list)
    for score_file in sorted((ROOT / "results").glob("*_replicate_*_scores.csv")):
        rows = read_csv(score_file)
        design = rows[0]["design"]
        replicate = int(re.search(r"replicate_(\d+)", rows[0]["replicate"])[1])
        dropout = int(rows[0].get("dropout_pct", 0))
        condition = dict(design=design, replicate=replicate, dropout_pct=dropout)
        assert len(rows) == len(labels[design]) == len({row["candidate_key"] for row in rows})
        screened = Counter()
        for row in rows:
            row.update(labels[design][row["candidate_key"]])
            if row["screened_retained"] == "TRUE":
                screened[row["label"]] += 1
            scores.append({**condition, **{k: v for k, v in row.items() if k not in {"design", "replicate", "dropout_pct"}}})
        coverage.append(dict(**condition, total=len(rows), screened_total=sum(screened.values()),
                             screened_true=screened["TRUE"], screened_confounder=screened["CONFOUNDER"],
                             screened_random=screened["RANDOM"]))
        for variant, column in VARIANTS.items():
            for task, accepted in TASKS.items():
                selected = [row for row in rows if row["label"] in accepted]
                truth = [row["label"] == "TRUE" for row in selected]
                values = [0.0 if row[column] == "NA" else float(row[column]) for row in selected]
                row = dict(**condition, method=variant, task=task, candidates=len(truth), positives=sum(truth),
                           AUROC=roc_auc_score(truth, values), AP=average_precision_score(truth, values))
                metrics.append(row)
                collected[(design, dropout, variant, task)].append(row)
    if not metrics:
        raise SystemExit("No PlantCellChat score files were found.")
    means = []
    for (design, dropout, variant, task), rows in sorted(collected.items()):
        values = {}
        for metric in ("AUROC", "AP"):
            group = [row[metric] for row in rows]
            values[f"{metric}_mean"] = statistics.mean(group)
            values[f"{metric}_sd"] = statistics.stdev(group) if len(group) > 1 else "NA"
        means.append(dict(design=design, dropout_pct=dropout, method=variant, task=task, n=len(rows), **values))
    write_csv(ROOT / "results/candidate_scores.csv", scores)
    write_csv(ROOT / "results/replicate_metrics.csv", metrics)
    write_csv(ROOT / "results/metrics_summary.csv", means)
    write_csv(ROOT / "results/native_screening_coverage.csv", coverage)


if __name__ == "__main__":
    main()
