"""Measure sensitivity to planted coupling with fixed raw-count marginals within domains."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from sklearn.metrics import average_precision_score, roc_auc_score


COUPLING_LEVELS = (0.0, 0.5, 0.9)
SEED = 2026120209


def level_directory(rho):
    return f"rho_{round(100 * rho):02d}"


def rank_map_within_domains(counts, field, groups):
    ranked = np.empty_like(counts)
    for indices in groups:
        order = np.argsort(field[indices], kind="stable")
        ranked[indices[order]] = np.sort(counts[indices])
        if not np.array_equal(np.sort(ranked[indices]), np.sort(counts[indices])):
            raise RuntimeError("Failed to preserve a domain's raw-count multiset")
    return ranked


def export_condition(root, matrix, pairs, norm, counts, replicate, rho):
    """Write fixed-candidate inputs for the other methods on exactly this condition."""
    level = root / level_directory(rho)
    metadata = level / "alternative"
    metadata.mkdir(parents=True, exist_ok=True)
    spot_ids = matrix.obs_names.rename("spot_id")
    if replicate == 1:
        catalogue = pairs[["pair_id", "label", "ligand", "receptor"]].copy()
        catalogue.insert(0, "candidate_key", [f"pair_{i:03d}" for i in range(1, len(catalogue) + 1)])
        catalogue[["candidate_key", "ligand", "receptor"]].to_csv(metadata / "candidates.csv", index=False)
        catalogue[["candidate_key", "pair_id", "label"]].to_csv(metadata / "evaluation_labels.csv", index=False)
        coordinates = pd.DataFrame(matrix.obsm["spatial"], columns=["x", "y"], index=spot_ids)
        coordinates["domain"] = matrix.obs["cell_type"].astype(str).to_numpy()
        coordinates.to_csv(metadata / "coordinates.csv")

    genes = sorted(set(pairs["ligand"]) | set(pairs["receptor"]))
    expression = pd.DataFrame(norm[:, matrix.var_names.get_indexer(genes)], index=spot_ids, columns=genes)
    expression_path = metadata / f"replicate_{replicate:02d}.csv"
    expression.to_csv(expression_path)

    raw = ad.AnnData(X=csr_matrix(counts), obs=matrix.obs.copy(), var=matrix.var.copy(),
                     obsm={"spatial": matrix.obsm["spatial"].copy()})
    raw_path = level / f"replicate_{replicate:02d}" / "counts.h5ad"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    incomplete = raw_path.with_name("counts.pending.h5ad")
    with ad.settings.override(allow_write_nullable_strings=True):
        raw.write_h5ad(incomplete, compression="gzip")
    incomplete.replace(raw_path)
    return {
        "replicate": replicate, "rho": rho,
        "counts_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "expression_sha256": hashlib.sha256(expression_path.read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alternative", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--export-inputs", action="store_true", help="Save matched raw and normalized scoring inputs.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    script = Path(__file__).resolve().parent / "simulation" / "fixed_candidate_scorers.py"
    spec = importlib.util.spec_from_file_location("benchmark_scoring", script)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    metadata = json.loads((args.alternative / "protocol.json").read_text(encoding="utf-8"))
    d0 = metadata["median_nearest_spacing"]
    pairs = pd.read_csv(args.alternative / "common" / "candidate_catalogue.csv")
    true_pairs = pairs.loc[pairs.label == "TRUE"]
    ligands = sorted(true_pairs.ligand.unique())
    receptors = sorted(true_pairs.receptor.unique())
    linked = true_pairs.groupby("receptor").ligand.agg(lambda genes: sorted(set(genes))).to_dict()

    protocol = {
        "seed": SEED,
        "coupling_levels": COUPLING_LEVELS,
        "replicates": 10,
        "input": str(args.alternative),
        "scorer_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "field": "Independent Gaussian noise filtered by the same row-normalized Gaussian spatial kernel.",
        "kernel_bandwidth": "1.5 times median nearest-neighbor separation",
        "receiver_field": "rho times the sum of linked ligand fields divided by sqrt(number of ligands), plus sqrt(1-rho**2) times an independent receiver field",
        "preserved": "Spot identities and domains, candidate identities and labels, every non-target gene entry, and raw count multisets within each domain for target genes.",
        "targets": "Remap TRUE genes by the corresponding field rank within domains. Use the same ligand maps across all rho conditions.",
        "interpretation": "rho is the latent mixing coefficient, not the correlation of observed counts. The designed intervention varies spatial coupling while keeping domain marginals and the field-generating kernel fixed.",
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    scores_out, metrics, checks, inputs = [], [], [], []
    for replicate, stream in enumerate(np.random.SeedSequence(SEED).spawn(10), 1):
        file = args.alternative / f"replicate_{replicate:02d}" / "counts.h5ad"
        matrix = ad.read_h5ad(file)
        genes = matrix.var_names.astype(str).to_numpy()
        columns = {gene: i for i, gene in enumerate(genes)}
        xy = np.asarray(matrix.obsm["spatial"])
        distances = cdist(xy, xy)
        kernel = np.exp(-0.5 * (distances / (1.5 * d0)) ** 2)
        kernel /= kernel.sum(axis=1, keepdims=True)
        domains = matrix.obs["cell_type"].astype(str).to_numpy()
        groups = [np.flatnonzero(domains == domain) for domain in sorted(set(domains))]
        counts = matrix.X.toarray() if hasattr(matrix.X, "toarray") else matrix.X.copy()
        if set(ligands).intersection(receptors):
            raise RuntimeError("A TRUE gene used in both roles needs an explicit shared-field rule")
        if (set(ligands) | set(receptors)) & set(pairs.loc[pairs.label != "TRUE", ["ligand", "receptor"]].to_numpy().ravel()):
            raise RuntimeError("A negative control shares a target gene")
        rng = np.random.default_rng(stream)
        fields = kernel @ rng.normal(size=(matrix.n_obs, len(ligands) + len(receptors)))
        ligand_fields = dict(zip(ligands, fields[:, :len(ligands)].T))
        receiver_noise = dict(zip(receptors, fields[:, len(ligands):].T))
        fixed_counts = counts.copy()
        for gene, field in ligand_fields.items():
            j = columns[gene]
            fixed_counts[:, j] = rank_map_within_domains(counts[:, j], field, groups)

        for rho in COUPLING_LEVELS:
            varied = fixed_counts.copy()
            for receptor, ligand_names in linked.items():
                shared = np.sum([ligand_fields[name] for name in ligand_names], axis=0) / np.sqrt(len(ligand_names))
                field = rho * shared + np.sqrt(1 - rho**2) * receiver_noise[receptor]
                j = columns[receptor]
                varied[:, j] = rank_map_within_domains(counts[:, j], field, groups)
            if varied.sum() != counts.sum():
                raise RuntimeError("Total counts changed")
            lib = varied.sum(axis=1)
            norm = np.log1p(varied * (10_000 / lib)[:, None])
            if args.export_inputs:
                inputs.append(export_condition(args.out / "inputs", matrix, pairs, norm, varied, replicate, rho))
            outputs = scorer.basic_scores(norm, genes, xy, pairs)
            outputs["SpatialDM 0.3.1"], _ = scorer.spatialdm_scores(norm, genes, xy, pairs, d0)
            for method, score in outputs.items():
                score = np.asarray(score)
                scores_out.extend({"replicate": replicate, "rho": rho, "method": method, "pair_id": pid, "label": label, "score": value}
                                  for pid, label, value in zip(pairs.pair_id, pairs.label, score))
                true = pairs.label == "TRUE"
                for task, use in (("TRUE versus non-TRUE", np.ones(len(pairs), dtype=bool)), ("TRUE versus CONFOUNDER", pairs.label != "RANDOM")):
                    metrics.append({"replicate": replicate, "rho": rho, "method": method, "task": task,
                                    "AUROC": roc_auc_score(true[use], score[use]),
                                    "AUPRC": average_precision_score(true[use], score[use])})
            checks.append({"replicate": replicate, "rho": rho, "all_target_gene_within_domain_marginals_preserved": True,
                           "matrix_total": int(varied.sum()), "min_spot_library_size": int(lib.min()), "spots": matrix.n_obs})
        print(f"Finished correlated-field control {replicate:02d}/10", flush=True)

    if args.export_inputs:
        pd.DataFrame(inputs).to_csv(args.out / "input_hashes.csv", index=False)
    pd.DataFrame(scores_out).to_csv(args.out / "candidate_scores.csv", index=False)
    pd.DataFrame(checks).to_csv(args.out / "integrity_checks.csv", index=False)
    data = pd.DataFrame(metrics)
    data.to_csv(args.out / "replicate_metrics.csv", index=False)
    summary = data.groupby(["task", "rho", "method"])[["AUROC", "AUPRC"]].agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary.to_csv(args.out / "summary.csv")


if __name__ == "__main__":
    main()
