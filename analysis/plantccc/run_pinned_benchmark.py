"""Run the pinned GitHub PlantCCC trainer with a fixed-candidate benchmark adapter."""

import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
import torch


COMMIT = "ec019312d2b1dba1d339ce125b607eeb16fcbe7b"
UPSTREAM_SHA256 = "b04a2789e01057ff71020bd3a45e559769157836e88aae4015c77392fbc47c49"


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_fixed_spots(matrix):
    """Use the archived transform on the shared, pre-simulation spot set."""
    raw = matrix.X.toarray() if sparse.issparse(matrix.X) else np.asarray(matrix.X)
    totals = raw.sum(axis=1, keepdims=True)
    if not np.isfinite(raw).all() or (raw < 0).any() or (totals <= 0).any():
        raise ValueError("Invalid expression or an empty library on the fixed tissue scaffold")
    normalized = np.log1p(raw / totals * 1e4)
    quantiles = np.zeros_like(normalized)
    for j in range(normalized.shape[1]):
        positive = normalized[:, j] > 0
        if positive.any():
            quantiles[positive, j] = rankdata(normalized[positive, j], method="max") / positive.sum()
    return normalized, quantiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--alternative", required=True, type=Path)
    parser.add_argument("--alternative-reference", type=Path, help="Shared geometry, catalogue and adapter for replacement B matrices.")
    parser.add_argument("--designs", nargs="+", choices=("A", "B"), default=("A", "B"))
    parser.add_argument("--dropout-pct", type=int, choices=(0, 20, 40, 60, 80), default=0)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--replicates", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--upstream", type=Path, default=Path(__file__).with_name("PlantCCC_ec019312.py"))
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    official_path = args.upstream
    if hashlib.sha256(official_path.read_bytes()).hexdigest() != UPSTREAM_SHA256:
        raise RuntimeError("The PlantCCC source differs from the verified GitHub snapshot")
    upstream = module_at("pinned_plantccc", official_path)
    reference = args.alternative_reference or args.alternative
    adapter_path = Path(__file__).resolve().parents[1] / "simulation" / "fixed_candidate_scorers.py"
    adapter = module_at("benchmark_adapter", adapter_path)
    params = json.loads((reference / "protocol.json").read_text(encoding="utf-8"))["gat_parameters"]
    seed = params["seed"]
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if args.cpu and torch.cuda.is_available():
        raise RuntimeError("Hide CUDA with CUDA_VISIBLE_DEVICES before running --cpu")

    shared = ad.read_h5ad(reference / "replicate_01" / "counts.h5ad", backed="r")
    spot_ids = shared.obs_names.tolist()
    xy = np.array(shared.obsm["spatial"])
    shared.file.close()
    distances = cKDTree(xy).query(xy, k=2)[0][:, 1]
    d0 = float(np.median(distances[distances > 0]))
    if args.dropout_pct:
        simulation = Path(__file__).resolve().parents[1] / "simulation"
        masker = module_at("benchmark_masking", simulation / "run_benchmark.py")
        mask_audit = pd.read_csv(simulation / "results" / "mask_audit.csv").set_index(
            ["design", "replicate", "dropout_pct"],
        )

    args.out.mkdir(parents=True, exist_ok=True)
    protocol = {
        "github_commit": COMMIT,
        "upstream_sha256": UPSTREAM_SHA256,
        "trainer": "train_plant_PlantCCC, unmodified upstream entry point",
        "candidate_adapter": str(adapter_path),
        "designs": args.designs,
        "dropout_pct": args.dropout_pct,
        "aggregation": params["pair_aggregation"],
        "input_geometry": "alternative design's fixed retained spots, identically ordered in both designs",
        "preprocessing": "Fixed pre-simulation QC cohort; validate nonempty libraries without applying a second post-generation gene-count filter; normalize to 10,000 and log1p; upper empirical CDF of positive values.",
        "training_epochs_max": args.epochs,
        "adapter_configuration": params,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    for rep in args.replicates:
        for design, folder, input_name, catalogue in (
            ("A", args.original, "semisim_plant_svca.h5ad", args.audit / "original" / "candidate_catalogue.csv"),
            ("B", args.alternative, "counts.h5ad", reference / "common" / "candidate_catalogue.csv"),
        ):
            if design not in args.designs:
                continue
            output = args.out / design / f"replicate_{rep:02d}"
            if (output / "metrics.csv").exists():
                continue
            output.mkdir(parents=True, exist_ok=True)
            matrix = ad.read_h5ad(folder / f"replicate_{rep:02d}" / input_name)[spot_ids].copy()
            if not np.array_equal(matrix.obsm["spatial"], xy):
                raise ValueError(f"Mismatched spot coordinates in {design} replicate {rep}")
            if args.dropout_pct:
                design_id = {"A": "original", "B": "alternative"}[design]
                raw_counts = sparse.csr_matrix(matrix.X)
                raw_counts.sum_duplicates()
                raw_counts.eliminate_zeros()
                raw_counts.sort_indices()
                _, masked, digest = next(masker.get_masked_counts(raw_counts, design_id, rep, (args.dropout_pct,)))
                expected = mask_audit.loc[(design_id, rep, args.dropout_pct)]
                if digest != expected["mask_sha256"] or masked.nnz != expected["retained_nonzero"]:
                    raise ValueError(f"Dropout mask does not match the common condition for {design} realization {rep}")
                matrix.X = masked
                (output / "mask_sha256.txt").write_text(digest + "\n", encoding="utf-8")
            truth = pd.read_csv(catalogue)
            pairs = truth[["pair_id", "ligand", "receptor"]].sort_values(["ligand", "receptor"]).copy()
            pairs["relation_id"] = np.arange(len(pairs))
            observed_labels = truth.set_index("pair_id")["label"]
            normalized, quantiles = prepare_fixed_spots(matrix)
            graph, pair_ids, explained = adapter.gat_graph(normalized, quantiles, matrix.var_names, xy, pairs, d0)
            if len(pair_ids) == 0:
                raise ValueError(f"No eligible edges in {design} replicate {rep}")
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

            settings = SimpleNamespace(**{
                **params,
                "num_epoch": args.epochs,
                "data_name": f"{design}_{rep:02d}",
                "model_name": "benchmark",
                "model_path": str(output / "checkpoints"),
                "embedding_path": str(output / "embeddings"),
            })
            print(f"Training PlantCCC design {design}, realization {rep:02d}, {len(pair_ids)} edges", flush=True)
            with (output / "train.log").open("w", encoding="utf-8") as log:
                with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    encoder = upstream.train_plant_PlantCCC(settings, graph, 50, graph.edge_attr.shape[1], 30)
            with torch.no_grad():
                encoder(graph.to(next(encoder.parameters()).device))
                raw = encoder.layer_attentions_raw[-1].mean(dim=-1).cpu().numpy().astype(float)
            if raw.shape != pair_ids.shape or not np.isfinite(raw).all():
                raise ValueError(f"Unexpected attention output in {design} replicate {rep}")
            spread = raw.max() - raw.min()
            scores = (raw - raw.min()) / spread if spread else np.full_like(raw, 0.5)
            results = []
            for pid in pairs["pair_id"]:
                values = scores[pair_ids == pid]
                top = max(1, math.ceil(0.2 * len(values)))
                score = float(np.sort(values)[-top:].mean()) if len(values) else 0.0
                results.append({"pair_id": pid, "label": observed_labels[pid], "score": score, "supported_edges": len(values)})
            candidates = pd.DataFrame(results)
            candidates.to_csv(output / "candidate_scores.csv", index=False)
            metrics = []
            for task, frame in (("TRUE versus non-TRUE", candidates), ("TRUE versus CONFOUNDER", candidates.loc[candidates.label != "RANDOM"])):
                positive = frame.label == "TRUE"
                metrics.append({
                    "design": design,
                    "replicate": rep,
                    "method": "PlantCCC (fixed-candidate adapter)",
                    "task": task,
                    "AUROC": roc_auc_score(positive, frame.score),
                    "AUPRC": average_precision_score(positive, frame.score),
                    "covered_pairs": int((frame.supported_edges > 0).sum()),
                    "total_pairs": len(frame),
                    "node_feature_variance": explained,
                })
            pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
            print(pd.DataFrame(metrics).to_string(index=False), flush=True)

    tables = [pd.read_csv(file) for file in sorted(args.out.glob("[AB]/replicate_*/metrics.csv"))]
    pd.concat(tables, ignore_index=True).to_csv(args.out / "replicate_metrics.csv", index=False)


if __name__ == "__main__":
    main()
