"""Re-run four score implementations on the two saved count-simulation designs."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits


RATES = (0, 20, 40, 60, 80)
SEED = 20261202
SHARED_QC_DETECTION = 200
DESIGN_IDS = {"original": 1, "alternative": 2}
TASKS = {"TRUE_vs_CONFOUNDER": ["TRUE", "CONFOUNDER"],
         "TRUE_vs_non_TRUE": ["TRUE", "CONFOUNDER", "RANDOM"]}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def import_scorer(path):
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("archived_scorer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def get_masked_counts(raw, design, replicate, rates=RATES):
    """Generate nested dropout masks in CSR row/column order."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, DESIGN_IDS[design], replicate]))
    uniforms = rng.random(raw.nnz)
    for rate in rates:
        retain = uniforms >= rate / 100
        masked = raw.copy()
        masked.data[~retain] = 0
        masked.eliminate_zeros()
        yield rate, masked, hashlib.sha256(np.packbits(retain).tobytes()).hexdigest()


def normalize_selected_genes(counts, selected):
    """Use all genes for library-size scaling, then read the scoring genes."""
    libraries = np.asarray(counts.sum(axis=1), dtype=float).ravel()
    scale = np.divide(1e4, libraries, out=np.zeros_like(libraries), where=libraries > 0)
    return np.log1p(counts[:, selected].toarray() * scale[:, None]), libraries


def fixed_support(alt_root, catalogues):
    spots = pd.read_csv(alt_root / "common" / "coordinates.csv")
    source = ad.read_h5ad(alt_root / "source" / "original_semisim_scaffold.h5ad")
    candidate_genes = {g for t in catalogues.values() for c in ["ligand", "receptor"] for g in t[c]}
    alt_genes = set(catalogues["alternative"]["ligand"]) | set(catalogues["alternative"]["receptor"])
    background = ~source.var_names.isin(alt_genes)
    counts = sparse.csr_matrix(source.layers["real_counts"])
    retained = np.asarray((counts[:, background] > 0).sum(axis=1)).ravel() >= SHARED_QC_DETECTION
    if not np.array_equal(source.obs_names[retained].to_numpy(), spots["spot_id"].to_numpy()):
        raise ValueError("The archived fixed spots do not reproduce from pre-simulation counts.")
    check_genes = [g for g in source.var_names if g not in candidate_genes]
    baseline = counts[retained][:, source.var_names.get_indexer(check_genes)]
    return spots, check_genes, baseline


def load_counts(path, spots, check_genes, baseline):
    a = ad.read_h5ad(path)
    subset = a.obs_names.get_indexer(spots["spot_id"])
    if np.any(subset < 0) or not a.obs_names.is_unique:
        raise ValueError(f"Fixed spot IDs are missing/duplicated in {path.name}")
    xy = np.asarray(a.obsm["spatial"])[subset]
    if not np.allclose(xy, spots[["x", "y"]], rtol=0, atol=1e-9):
        raise ValueError(f"Coordinates disagree with the fixed support in {path.name}")
    if not np.array_equal(a.obs["cell_type"].astype(str).to_numpy()[subset], spots["domain"]):
        raise ValueError(f"Domains disagree with the fixed support in {path.name}")
    counts = sparse.csr_matrix(a.X)[subset].tocsr()
    counts.sum_duplicates()
    counts.eliminate_zeros()
    counts.sort_indices()
    if np.any(counts.data < 0) or np.any(counts.data != np.floor(counts.data)):
        raise ValueError(f"Counts are not nonnegative integers in {path.name}")
    background = counts[:, a.var_names.get_indexer(check_genes)]
    if (background != baseline).nnz:
        raise ValueError(f"Unchanged background counts disagree in {path.name}")
    return counts, a.var_names


def score_condition(scorer, norm, genes, xy, pairs, d0):
    outputs = scorer.basic_scores(norm, genes, xy, pairs)
    variable = dict(zip(genes, (np.ptp(norm, axis=0) > 0)))
    estimable = pairs["ligand"].map(variable) & pairs["receptor"].map(variable)
    dm = np.zeros(len(pairs))
    if estimable.any():
        dm[estimable], _ = scorer.spatialdm_scores(norm, genes, xy, pairs.loc[estimable], d0)
    outputs["SpatialDM 0.3.1"] = dm
    return outputs, estimable.to_numpy()


def evaluate(data, scorer):
    result = []
    columns = ["design", "replicate", "dropout_pct", "method"]
    for key, group in data.groupby(columns, sort=False):
        for task, labels in TASKS.items():
            selected = group[group["label"].isin(labels)]
            truth = selected["label"].eq("TRUE").to_numpy()
            values = selected["score"].to_numpy()
            positives = int(truth.sum())
            correct_at_5 = scorer.tie_aware_top(truth, values, 5)
            result.append(dict(zip(columns, key), task=task, candidates=len(selected), positives=positives,
                               AUROC=roc_auc_score(truth, values), AP=average_precision_score(truth, values),
                               recall_at_5=correct_at_5 / positives, precision_at_5=correct_at_5 / 5,
                               recall_at_n_positive=scorer.tie_aware_top(truth, values, positives) / positives))
    return pd.DataFrame(result)


def write_results(output, scores, mask_rows, catalogues, rates, scorer):
    catalog = pd.concat([frame.assign(design=design) for design, frame in catalogues.items()])
    score_table = pd.concat(scores).merge(catalog[["design", "pair_id", "ligand", "receptor", "label"]],
                                         on=["design", "pair_id"], validate="many_to_one")
    if score_table.duplicated(["design", "replicate", "dropout_pct", "method", "pair_id"]).any():
        raise ValueError("Duplicated candidate score rows.")
    if not np.isfinite(score_table["score"]).all():
        raise ValueError("Nonfinite scores were unexpectedly exported.")
    score_table.to_csv(output / "candidate_scores.csv", index=False)
    mask_table = pd.DataFrame(mask_rows)
    mask_table.to_csv(output / "mask_audit.csv", index=False)
    metrics = evaluate(score_table, scorer)
    metrics.to_csv(output / "replicate_metrics.csv", index=False)
    summary = (metrics.groupby(["design", "task", "dropout_pct", "method"], as_index=False)
               .agg(n=("replicate", "size"), AUROC_mean=("AUROC", "mean"), AUROC_sd=("AUROC", "std"),
                    AP_mean=("AP", "mean"), AP_sd=("AP", "std"), candidates=("candidates", "first"),
                    positives=("positives", "first"), recall_at_5_mean=("recall_at_5", "mean"),
                    recall_at_5_sd=("recall_at_5", "std"), precision_at_5_mean=("precision_at_5", "mean"),
                    precision_at_5_sd=("precision_at_5", "std"),
                    recall_at_n_positive_mean=("recall_at_n_positive", "mean"),
                    recall_at_n_positive_sd=("recall_at_n_positive", "std")))
    summary.to_csv(output / "summary.csv", index=False)
    if 0 in rates:
        reference = metrics.loc[metrics["dropout_pct"].eq(0)].drop(columns=["dropout_pct"])
        compared = metrics.merge(reference, on=["design", "replicate", "method", "task"],
                                 suffixes=("", "_unmasked"), validate="many_to_one")
        for name in ["AUROC", "AP"]:
            compared[f"{name}_change_from_unmasked"] = compared[name] - compared[f"{name}_unmasked"]
        compared.to_csv(output / "paired_dropout_changes.csv", index=False)


def main(args):
    if args.ml_deps is not None:
        sys.path.insert(0, str(args.ml_deps))
    import spatialdm

    if spatialdm.__version__ != "0.3.1":
        raise ValueError(f"Expected SpatialDM 0.3.1, found {spatialdm.__version__}")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    alt_root = args.alternative
    scorer_path = Path(__file__).with_name("fixed_candidate_scorers.py")
    scorer = import_scorer(scorer_path)
    catalogues = {"original": pd.read_csv(args.original_catalogue),
                  "alternative": pd.read_csv(alt_root / "common" / "candidate_catalogue.csv")}
    spots, check_genes, baseline = fixed_support(alt_root, catalogues)
    spots.to_csv(output / "fixed_spots.csv", index=False)
    xy = spots[["x", "y"]].to_numpy()
    nearest = cKDTree(xy).query(xy, k=2)[0][:, 1]
    if np.any(nearest <= 0):
        raise ValueError("Duplicate coordinates would make the reference neighborhood ambiguous.")
    d0 = float(np.median(nearest))

    inputs = []
    scores = []
    mask_rows = []
    for design, catalogue in catalogues.items():
        pairs = catalogue[["pair_id", "ligand", "receptor"]]
        needed = sorted(set(pairs["ligand"]) | set(pairs["receptor"]))
        root, filename = ((args.original, "semisim_plant_svca.h5ad") if design == "original"
                          else (alt_root, "counts.h5ad"))
        for replicate in args.replicates:
            path = root / f"replicate_{replicate:02d}" / filename
            raw, genes = load_counts(path, spots, check_genes, baseline)
            selected = genes.get_indexer(needed)
            if np.any(selected < 0):
                raise ValueError(f"Scoring genes were not found in {path.name}")
            inputs.append({"design": design, "replicate": replicate, "dataset_sha256": sha256(path)})
            for rate, counts, mask_hash in get_masked_counts(raw, design, replicate, args.rates):
                norm, libraries = normalize_selected_genes(counts, selected)
                with threadpool_limits(limits=2):
                    by_method, estimable = score_condition(scorer, norm, needed, xy, pairs, d0)
                for method, values in by_method.items():
                    scores.append(pd.DataFrame(dict(design=design, replicate=replicate, dropout_pct=rate,
                                                    method=method, pair_id=pairs["pair_id"], score=values,
                                                    nonconstant_pair=estimable)))
                mask_rows.append(dict(design=design, replicate=replicate, dropout_pct=rate,
                                      original_nonzero=raw.nnz, retained_nonzero=counts.nnz,
                                      realized_dropout=1-counts.nnz/raw.nnz, empty_libraries=int((libraries == 0).sum()),
                                      neutralized_spatialdm_pairs=int((~estimable).sum()), mask_sha256=mask_hash))
            print(f"{design} realization {replicate:02d} completed", flush=True)
    write_results(output, scores, mask_rows, catalogues, args.rates, scorer)
    pd.DataFrame(inputs).to_csv(output / "input_hashes.csv", index=False)
    metadata = dict(seed=SEED, random_generator="NumPy PCG64 (default_rng)",
                    seeds="SeedSequence([20261202, design_id, replicate]); original=1, alternative=2",
                    masking="U~Uniform(0,1) drawn once per stored positive entry in sorted CSR row/column order. "
                            "An entry is removed when its draw is below the stated rate, nesting masks across rates "
                            "and sharing each masked count matrix across methods.",
                    n_spots=len(spots), n_unchanged_genes_checked=len(check_genes),
                    spot_qc="At least 200 detected background genes in pre-simulation reference counts, excluding all "
                            "58 genes modified in the alternative construction. Same fixed locations in both designs. "
                            "No spot removed or added after masking.",
                    normalization="Full-library normalization to 10000 followed by log1p, after masking.",
                    methods="Archived identical baseline and bivariate Moran functions plus SpatialDM 0.3.1 global z-score.",
                    spatialdm_degenerate="Any pair where either gene is constant receives neutral z=0.",
                    spatialdm_length_scale=2*d0, scorer_sha256=sha256(scorer_path),
                    condition_rates=args.rates, realizations=args.replicates,
                    versions={name: importlib.metadata.version(name) for name in
                              ["spatialdm", "numpy", "scipy", "pandas", "scikit-learn", "anndata"]})
    (output / "protocol.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["original", "original-catalogue", "alternative", "output"]:
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--ml-deps", type=Path, help="Optional SpatialDM dependency directory.")
    parser.add_argument("--replicates", nargs="+", type=int, default=list(range(1, 11)),
                        choices=range(1, 11))
    parser.add_argument("--rates", nargs="+", type=int, default=list(RATES), choices=RATES)
    main(parser.parse_args())
