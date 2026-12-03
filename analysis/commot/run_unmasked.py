"""Run official COMMOT scoring on the fixed candidates in both unmasked designs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from types import ModuleType
import warnings

import anndata
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
METHOD = "COMMOT 0.0.3"
DESIGNS = ("original", "alternative")
EXPECTED_PAIRS = {"original": 15, "alternative": 30}
SCORER_HASH = "82006d4bd9eb7665dd9c35788c574fd6db53f9c27fc4478ea92f5165f375ecb9"
RELEASE_HASH = "f31e73cbc65058598fbde5f22c9ebc7d0b9466793a5729342d3192dbda599bd9"


@lru_cache(maxsize=1)
def load_scorer(packages):
    source = packages / "commot" / "tools" / "_spatial_communication.py"
    if sha256(source.read_bytes()).hexdigest() != SCORER_HASH:
        raise ValueError("The installed COMMOT scoring module does not match the verified 0.0.3 release.")
    sys.path.insert(0, str(packages))
    # Import the official scoring module without loading optional downstream tools.
    for name, location in (("commot", source.parents[1]), ("commot.tools", source.parent)):
        namespace = ModuleType(name)
        namespace.__path__ = [str(location)]
        sys.modules[name] = namespace
    if not hasattr(np, "Inf"):
        np.Inf = np.inf  # Name removed in NumPy 2.0. The numerical value is unchanged.
    os.environ["POT_BACKEND_DISABLE_PYTORCH"] = "1"
    from commot.tools._spatial_communication import spatial_communication

    return spatial_communication


@lru_cache(maxsize=2)
def read_design(inputs, design):
    directory = inputs / design
    meta = pd.read_csv(directory / "coordinates.csv", index_col=0)
    xy = meta[["x", "y"]].to_numpy(float)
    if len(meta) != 496 or not meta.index.is_unique or np.unique(xy, axis=0).shape[0] != len(xy):
        raise ValueError(f"Unexpected coordinate scaffold for {design}.")
    candidates = pd.read_csv(directory / "candidates.csv")
    if len(candidates) != EXPECTED_PAIRS[design] or candidates.duplicated(["ligand", "receptor"]).any():
        raise ValueError(f"Unexpected candidate list for {design}.")
    db = pd.DataFrame(candidates[["ligand", "receptor"]].assign(pathway="unspecified").to_numpy())
    radius = float(3.5 * np.median(cKDTree(xy).query(xy, k=2)[0][:, 1]))
    return meta.index, xy, candidates, db, radius


def score(job):
    inputs, packages, design, replicate, *mask_rate = job
    spatial_communication = load_scorer(packages)
    spot_ids, xy, candidates, db, radius = read_design(inputs, design)
    stem = f"replicate_{replicate:02d}"
    if mask_rate and mask_rate[0]:
        stem += f"_dropout_{mask_rate[0]:02d}"
    expression_path = inputs / design / f"{stem}.csv"
    expression = pd.read_csv(expression_path, index_col=0)
    if not expression.index.equals(spot_ids) or not expression.columns.is_unique:
        raise ValueError(f"Unexpected expression matrix indexing in {expression_path.name}.")
    genes = set(candidates.ligand) | set(candidates.receptor)
    if not genes.issubset(expression.columns) or not (expression.to_numpy() >= 0).all():
        raise ValueError(f"Missing genes or invalid expression in {expression_path.name}.")
    adata = anndata.AnnData(
        csr_matrix(expression.to_numpy()),
        obs=pd.DataFrame(index=expression.index),
        var=pd.DataFrame(index=expression.columns),
    )
    adata.obsm["spatial"] = xy
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Series.__getitem__ treating keys as positions is deprecated",
            category=FutureWarning,
        )
        spatial_communication(
            adata, database_name="panel", df_ligrec=db, dis_thr=radius,
            heteromeric=False, smooth=False,
        )
    values = []
    for pair in candidates.itertuples(index=False):
        interaction = adata.obsp[f"commot-panel-{pair.ligand}-{pair.receptor}"]
        coo = interaction.tocoo()
        values.append(float(coo.data[coo.row != coo.col].sum()))
    scores = np.array(values)
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError(f"Invalid transport scores for {design} realization {replicate}.")
    result = candidates.assign(design=design, replicate=replicate, method=METHOD, score=scores)
    return result, sha256(expression_path.read_bytes()).hexdigest()


def evaluate(scores, inputs):
    labels = pd.concat([
        pd.read_csv(inputs / design / "evaluation_labels.csv").assign(design=design)
        for design in DESIGNS
    ])
    scores = scores.merge(labels, on=["design", "candidate_key"], how="left", validate="many_to_one")
    if set(scores["label"]) != {"TRUE", "CONFOUNDER", "RANDOM"}:
        raise ValueError("Missing candidate labels.")
    output = []
    for (design, replicate), pairs in scores.groupby(["design", "replicate"], sort=False):
        tasks = {
            "TRUE_vs_non_TRUE": pairs,
            "TRUE_vs_CONFOUNDER": pairs.loc[pairs["label"].ne("RANDOM")],
        }
        for task, pairs_for_task in tasks.items():
            truth = pairs_for_task["label"].eq("TRUE")
            result = pairs_for_task["score"]
            output.append({
                "design": design, "task": task, "method": METHOD, "replicate": replicate,
                "AUROC": roc_auc_score(truth, result), "AP": average_precision_score(truth, result),
            })
    return scores, pd.DataFrame(output)


def run(inputs, packages, output, workers):
    from time import perf_counter

    jobs = [(inputs, packages, design, replicate) for design in DESIGNS for replicate in range(1, 11)]
    first_spots, first_xy, _, _, first_radius = read_design(inputs, DESIGNS[0])
    last_spots, last_xy, _, _, last_radius = read_design(inputs, DESIGNS[1])
    if not first_spots.equals(last_spots) or not np.array_equal(first_xy, last_xy) or first_radius != last_radius:
        raise ValueError("Both designs must use the same ordered coordinates.")
    print(f"COMMOT on {len(jobs)} unmasked realizations, spatial radius {first_radius:.6f}.", flush=True)

    started = perf_counter()
    tables, hashes = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for job, (scores, input_hash) in zip(jobs, pool.map(score, jobs), strict=True):
            _, _, design, replicate = job
            tables.append(scores)
            hashes.append({"design": design, "replicate": replicate, "expression_sha256": input_hash})
            print(f"{design}, realization {replicate:02d}, {len(scores)} scores, {perf_counter()-started:.1f} s elapsed.", flush=True)

    scored, metrics = evaluate(pd.concat(tables, ignore_index=True), inputs)
    if len(scored) != 450 or len(metrics) != 40 or len({x["expression_sha256"] for x in hashes}) != 20:
        raise ValueError("The two-design comparison is incomplete or contains repeated expression matrices.")
    output.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output / "candidate_scores.csv", index=False)
    metrics.to_csv(output / "replicate_metrics.csv", index=False)
    pd.DataFrame(hashes).to_csv(output / "input_hashes.csv", index=False)
    record = {
        "release": "https://pypi.org/project/commot/0.0.3/",
        "source_archive_sha256": RELEASE_HASH,
        "scoring_module_sha256": SCORER_HASH,
        "scoring_entry_point": "commot.tools._spatial_communication.spatial_communication",
        "software_version": {
            name: importlib.metadata.version(name)
            for name in ("anndata", "numpy", "pandas", "scipy", "scikit-learn")
        },
        "pot": "0.9.6.post1",
        "input": "The benchmark's frozen 496-spot log1p normalized unmasked expression and fixed candidate lists.",
        "distance_threshold": "3.5 times the median nearest-neighbor distance",
        "distance_threshold_value": first_radius,
        "other_options": {"heteromeric": False, "smooth": False, "unlisted": "release defaults"},
        "candidate_score": "Sum of official transport scores between distinct locations for each candidate.",
        "label_use": "Class labels joined after scoring solely to evaluate AUROC and AP.",
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }
    (output / "protocol.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Completed all 20 runs in {perf_counter()-started:.1f} s.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dependencies", type=Path, required=True, help="Extracted COMMOT 0.0.3 release and runtime packages.")
    parser.add_argument("--inputs", type=Path, default=ROOT / "plantcellchat" / "inputs")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--workers", type=int, default=4)
    options = parser.parse_args()
    run(options.inputs, options.dependencies, options.output, options.workers)
