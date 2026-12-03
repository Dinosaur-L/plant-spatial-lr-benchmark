"""Score pre-edge maize candidates on one annotated section with a shared null."""

import argparse
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import sys
from time import perf_counter

import anndata as ad
import h5py
from numba import njit, prange, set_num_threads
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits


METHODS = (
    "Expression product",
    "Expression + proximity",
    "Bivariate Moran",
    "SpatialDM 0.3.1 (global z)",
)


def digest(path):
    with path.open("rb") as source:
        result = sha256()
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            result.update(block)
        return result.hexdigest()


def code_coords(x, y):
    return np.asarray(x, dtype=np.int64) * (1 << 32) + np.asarray(y, dtype=np.int64)


def read_processed(path, spots, genes):
    with h5py.File(path, "r") as source:
        spot_names = source["obs/_index"].asstr()[:]
        all_genes = pd.Index(source["var/_index"].asstr()[:])
        coordinates = source["obsm/spatial"][:]
        if not (np.array_equal(spot_names, spots.spot_id) and np.array_equal(coordinates, spots[["x", "y"]])):
            raise ValueError("Processed source and saved spatial annotation differ in spot order or coordinates.")
        layer = source["layers/raw_count"]
        values = layer["data"][:]
        matrix = sparse.csr_matrix((values, layer["indices"][:], layer["indptr"][:]), shape=tuple(layer.attrs["shape"]))
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("Invalid expression in the processed input.")
        matrix.eliminate_zeros()
        detected_genes = np.diff(matrix.indptr)
        library = np.asarray(matrix.sum(axis=1)).ravel()
        available = all_genes.get_indexer(genes)
        selected = np.zeros((len(spots), len(genes)), dtype=np.float64)
        selected[:, available >= 0] = matrix[:, available[available >= 0]].toarray()
    return selected, library, detected_genes, {
        "source_genes": len(all_genes),
        "source_spots": len(spot_names),
        "coordinates_matched": len(spot_names),
        "gene_identifiers_match_source": int((available >= 0).sum()),
        "source_semantics": "Processed fractional layer named raw_count; not integer UMI counts.",
    }


def read_raw(path, spots, genes):
    keys = code_coords(spots.x, spots.y)
    order = keys.argsort()
    sorted_keys = keys[order]
    selected = np.zeros((len(spots), len(genes)), dtype=np.float64)
    library = np.zeros(len(spots), dtype=np.int64)
    unique_genes = np.zeros(len(spots), dtype=np.int32)
    n_rows = 0
    matched_rows = 0
    all_genes = set()
    all_keys = set()
    last_group = None
    for chunk in pd.read_csv(
        path, sep="\t", usecols=["x", "y", "MIDCount", "geneID"], chunksize=250_000,
        dtype={"x": np.int64, "y": np.int64, "MIDCount": np.int64, "geneID": str},
    ):
        n_rows += len(chunk)
        x = chunk.x.to_numpy()
        y = chunk.y.to_numpy()
        if np.any(chunk.MIDCount <= 0) or chunk.geneID.isna().any():
            raise ValueError("Nonpositive or invalid raw records.")
        chunk_keys = code_coords(x, y)
        all_keys.update(np.unique(chunk_keys).tolist())
        all_genes.update(chunk.geneID.unique().tolist())
        indices = np.searchsorted(sorted_keys, chunk_keys)
        safe_index = np.minimum(indices, len(keys) - 1)
        matched = sorted_keys[safe_index] == chunk_keys
        matched_rows += int(matched.sum())
        group = chunk.loc[matched, ["x", "y", "geneID"]]
        if group.duplicated().any():
            raise ValueError("Duplicate raw spot–gene records within a chunk.")
        if last_group is not None and len(group):
            first = group.iloc[0]
            first_group = group[(group.x == first.x) & (group.y == first.y)]
            if (first.x == last_group.iloc[-1].x and first.y == last_group.iloc[-1].y
                    and not set(first_group.geneID).isdisjoint(last_group.geneID)):
                raise ValueError("Duplicate raw spot–gene records straddling a chunk.")
        if len(group):
            last = group.iloc[-1]
            last_group = group[(group.x == last.x) & (group.y == last.y)]
        position = order[safe_index[matched]]
        counts = chunk.MIDCount.to_numpy()[matched]
        np.add.at(library, position, counts)
        np.add.at(unique_genes, position, 1)
        gene_columns = genes.get_indexer(chunk.geneID[matched])
        wanted = gene_columns >= 0
        np.add.at(selected, (position[wanted], gene_columns[wanted]), counts[wanted])
    return selected, library, unique_genes, {
        "source_rows": n_rows,
        "matched_rows": matched_rows,
        "source_genes": len(all_genes),
        "source_spots": len(all_keys),
        "coordinates_matched": int((library > 0).sum()),
        "gene_identifiers_match_source": sum(gene in all_genes for gene in genes),
        "source_semantics": "Public raw GEM bin50 integer MIDCount, exact x and y match without imputation.",
    }


def spatial_weights(xy):
    n = len(xy)
    distances, indices = cKDTree(xy).query(xy, k=20)
    near = np.stack([indices[i, indices[i] != i][:6] for i in range(n)])
    direct = np.stack([distances[i, indices[i] != i][:6] for i in range(n)])
    if np.any(direct <= 0):
        raise ValueError("Distinct spatial coordinates are required.")
    local = np.median(direct, axis=1)
    weights = 1 / (1 + direct / local[:, None])
    knn = sparse.csr_matrix((weights.ravel(), (np.repeat(np.arange(n), 6), near.ravel())), shape=(n, n))
    knn = (knn + knn.T) * 0.5
    return knn, float(np.median(direct[:, 0]))


def centered_unit(values):
    centered = values - values.mean(axis=0)
    norm = np.sqrt(np.square(centered).sum(axis=0))
    if (norm == 0).any():
        raise ValueError("Constant detected gene found after normalization.")
    return centered / norm


def spatialdm_coefficients(norm, xy, genes, pairs, ligand, near_unit):
    import spatialdm as sdm

    if metadata.version("spatialdm") != "0.3.1":
        raise ValueError("This scorer was verified with SpatialDM 0.3.1.")
    if not hasattr(sparse.spmatrix, "A"):
        # SpatialDM 0.3.1 references the removed SciPy sparse-matrix .A property.
        sparse.spmatrix.A = property(lambda matrix: matrix.toarray())
    a = ad.AnnData(norm, var=pd.DataFrame(index=genes))
    a.obsm["spatial"] = xy
    ix = pairs.pair_id.to_numpy()
    a.uns["ligand"] = pd.DataFrame({"Ligand0": pairs.ligand.to_numpy()}, index=ix)
    a.uns["receptor"] = pd.DataFrame({"Receptor0": pairs.receptor.to_numpy()}, index=ix)
    a.uns["geneInter"] = pd.DataFrame({"annotation": ["Secreted Signaling"] * len(ix)}, index=ix)
    a.uns["mean"] = "algebra"
    sdm.weight_matrix(a, l=2 * near_unit, cutoff=0.1, n_nearest_neighbors=6, single_cell=True)
    sdm.spatialdm_global(a, n_perm=0, method="z-score", nproc=1)
    official = a.uns["global_res"].loc[ix, "z"].to_numpy(float)
    scale = a.uns["global_stat"]["z"]["st"]
    projected = a.obsp["weight"] @ centered_unit(ligand)
    coeff = projected / scale
    return np.asarray(coeff), official, a.obsp["weight"].count_nonzero()


@njit(parallel=True, cache=True)
def score_maps(maps, coefficients, receptor, receptor_centered):
    n_maps, n_spots = maps.shape
    n_pairs = receptor.shape[0]
    out = np.empty((n_maps, n_pairs, 4), np.float64)
    for b in prange(n_maps):
        for pair in range(n_pairs):
            expr = 0.0
            near = 0.0
            moran = 0.0
            spatialdm = 0.0
            for spot in range(n_spots):
                source = maps[b, spot]
                r = receptor[pair, source]
                rc = receptor_centered[pair, source]
                expr += coefficients[0, pair, spot] * r
                near += coefficients[1, pair, spot] * r
                moran += coefficients[2, pair, spot] * rc
                spatialdm += coefficients[3, pair, spot] * rc
            out[b, pair, 0] = expr
            out[b, pair, 1] = near
            out[b, pair, 2] = moran
            out[b, pair, 3] = spatialdm
    return out


def strata_for_spots(domains, xy, block_span):
    if block_span is None:
        return domains
    blocks = np.floor(xy / block_span).astype(int)
    return np.array([f"{domain}/{x}/{y}" for domain, (x, y) in zip(domains, blocks)])


def make_maps(n_spots, strata, count, seed, by_stratum=False):
    identity = np.arange(n_spots, dtype=np.int32)
    maps = np.tile(identity, (count + 1, 1))
    groups = [np.flatnonzero(strata == group) for group in np.unique(strata)]
    rng = np.random.default_rng(seed)
    if by_stratum:
        # Generator.permuted applies independent permutations to each row slice.
        for group in groups:
            if len(group) > 1:
                maps[1:, group] = rng.permuted(np.broadcast_to(group, (count, len(group))), axis=1)
    else:
        for row in maps[1:]:
            for group in groups:
                row[group] = rng.permutation(group)
    if not all(np.array_equal(np.sort(maps[1, group]), group) for group in groups):
        raise ValueError("Permutation crossed domains.")
    return maps, groups


def main(args):
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.spatialdm_deps is not None:
        sys.path.insert(0, str(args.spatialdm_deps))
    spots = pd.read_csv(args.spots)
    pairs = pd.read_csv(args.prior)
    required = {"ligand", "receptor", "pair_id"}
    if not required.issubset(pairs.columns) or pairs.empty or pairs[list(required)].isna().any().any():
        raise ValueError("Expected a nonempty fixed candidate panel with ligand, receptor and pair_id columns.")
    if pairs.duplicated(["ligand", "receptor"]).any() or pairs.pair_id.duplicated().any():
        raise ValueError("The fixed panel must contain unique directed pairs and pair IDs.")
    if spots.spot_id.duplicated().any() or spots.duplicated(["x", "y"]).any() or spots.domain.isna().any():
        raise ValueError("Invalid annotated spatial reference.")
    genes = pd.Index(sorted(set(pairs.ligand) | set(pairs.receptor)))
    print(f"Reading {args.mode} expression for {len(spots):,} annotated positions", flush=True)
    reader = read_raw if args.mode == "raw" else read_processed
    values, library, n_detected, data = reader(args.input, spots, genes)
    keep_spots = (n_detected >= args.min_genes) & (library > 0)
    if args.fixed_qc:
        fixed_spot_table = pd.read_csv(args.fixed_qc / "spot_qc.csv")
        fixed_spots = fixed_spot_table.loc[fixed_spot_table.retained, "spot_id"]
        required_spots = spots.spot_id.isin(fixed_spots).to_numpy()
        if required_spots.sum() != len(fixed_spots) or not keep_spots[required_spots].all():
            raise ValueError("A spot from the fixed analysis panel fails the current input QC.")
        keep_spots = required_spots
    print(json.dumps(data), flush=True)
    spot_table = spots.assign(retained=keep_spots, detected_genes=n_detected, input_library=library)
    spot_table.to_csv(args.output / "spot_qc.csv", index=False)
    detections = pd.Series((values[keep_spots] > 0).sum(axis=0), index=genes)
    pairs["ligand_detected_spots"] = pairs.ligand.map(detections)
    pairs["receptor_detected_spots"] = pairs.receptor.map(detections)
    pairs["retained"] = np.minimum(pairs.ligand_detected_spots, pairs.receptor_detected_spots) >= args.min_spots
    if args.fixed_qc:
        fixed_pair_table = pd.read_csv(args.fixed_qc / "candidate_qc.csv")
        fixed_pairs = fixed_pair_table.loc[fixed_pair_table.retained, "pair_id"]
        required_pairs = pairs.pair_id.isin(fixed_pairs)
        if required_pairs.sum() != len(fixed_pairs) or not pairs.loc[required_pairs, "retained"].all():
            raise ValueError("A candidate from the fixed analysis panel fails the current input QC.")
        pairs["retained"] = required_pairs
    pairs.to_csv(args.output / "candidate_qc.csv", index=False)
    pairs = pairs.loc[pairs.retained].drop(columns="retained").reset_index(drop=True)
    used_genes = pd.Index(sorted(set(pairs.ligand) | set(pairs.receptor)))
    print(f"Retained {int(keep_spots.sum()):,} spots and {len(pairs)} candidates", flush=True)
    norm = np.log1p(values[keep_spots][:, genes.get_indexer(used_genes)] * (10_000 / library[keep_spots, None]))
    xy = spots.loc[keep_spots, ["x", "y"]].to_numpy(float)
    domains = spots.loc[keep_spots, "domain"].to_numpy()
    ligand = norm[:, used_genes.get_indexer(pairs.ligand)]
    receptor = norm[:, used_genes.get_indexer(pairs.receptor)]
    ligand_centered = centered_unit(ligand)
    receptor_centered = centered_unit(receptor)
    with threadpool_limits(limits=1):
        knn, nearest = spatial_weights(xy)
        spatialdm, official, spatialdm_edges = spatialdm_coefficients(norm, xy, used_genes, pairs, ligand, nearest)
        expected = (spatialdm * receptor_centered).sum(axis=0)
        official_error = float(np.max(np.abs(official - expected)))
        if not np.allclose(official, expected, atol=1e-10, rtol=1e-11):
            raise ValueError(f"SpatialDM optimized projection fails verification ({official_error}).")
        coeff = np.ascontiguousarray(np.stack((
            (ligand / len(xy)).T,
            ((knn.T @ ligand) / knn.sum()).T,
            ((knn.T @ ligand_centered) * (len(xy) / knn.sum())).T,
            spatialdm.T,
        )))
    strata = strata_for_spots(domains, xy, args.block_span)
    maps, groups = make_maps(len(xy), strata, args.permutations, args.seed, by_stratum=args.block_span is not None)
    print(f"Scoring four methods on {args.permutations:,} shared receptor maps", flush=True)
    set_num_threads(args.threads)
    scores = score_maps(maps, coeff, np.ascontiguousarray(receptor.T), np.ascontiguousarray(receptor_centered.T))
    observed = scores[0]
    perm = scores[1:]
    observed_checks = np.column_stack((
        (ligand * receptor).mean(axis=0),
        (ligand * (knn @ receptor)).sum(axis=0) / knn.sum(),
        (ligand_centered * (knn @ receptor_centered)).sum(axis=0) * len(xy) / knn.sum(),
        official,
    ))
    error = float(np.max(np.abs(observed - observed_checks)))
    if not np.allclose(observed, observed_checks, atol=1e-10, rtol=1e-11):
        raise ValueError(f"Observed scores fail independent calculation ({error}).")
    pvalue = (1 + (perm >= observed - 1e-12).sum(axis=0)) / (args.permutations + 1)
    limits = np.quantile(perm, [0.025, 0.5, 0.975], axis=0)
    table = []
    for i, name in enumerate(METHODS):
        result = pairs.copy()
        result["method"] = name
        result["observed_rank"] = rankdata(-observed[:, i], method="average")
        result["observed_score"] = observed[:, i]
        result["null_mean"] = perm[:, :, i].mean(axis=0)
        result["null_q025"], result["null_median"], result["null_q975"] = limits[:, :, i]
        result["empirical_P"] = pvalue[:, i]
        result["BH_within_method"] = multipletests(pvalue[:, i], method="fdr_bh")[1]
        table.append(result)
    result = pd.concat(table, ignore_index=True)
    result.to_csv(args.output / "candidate_scores.csv", index=False)
    ranks = result.pivot(index="pair_id", columns="method", values="observed_rank")
    ranks.corr(method="spearman").to_csv(args.output / "rank_spearman.csv")
    with (args.output / "permutation_scores.npz").open("wb") as archive:
        np.savez_compressed(archive, observed=observed, null_scores=perm, pair_ids=pairs.pair_id.to_numpy(str),
                            methods=np.array(METHODS), seed=args.seed)
    summary = {
        **data,
        "input_sha256": digest(args.input),
        "prior_sha256": digest(args.prior),
        "spot_reference_sha256": digest(args.spots),
        "input_basename": args.input.name,
        "mode": args.mode,
        "source_annotated_spots": len(spots),
        "retained_spots": len(xy),
        "domains": {str(key): int(value) for key, value in pd.Series(domains).value_counts().sort_index().items()},
        "candidate_input": len(args.prior.read_text(encoding="utf-8-sig").splitlines()) - 1,
        "fixed_spots_and_pairs_from": args.fixed_qc.name if args.fixed_qc else None,
        "retained_pairs": len(pairs),
        "min_genes_per_spot": args.min_genes,
        "min_detected_spots_per_gene_in_pair": args.min_spots,
        "methods": METHODS,
        "spatialdm_opts": {"version": "0.3.1", "kernel_l": 2 * nearest, "cutoff": 0.1, "n_neighbors": None,
                           "n_nearest_neighbors": 6, "single_cell_graph_diagonal_zero": True,
                           "all_pairs_uniform_secreted_kernel": True, "graph_nonzero": int(spatialdm_edges)},
        "knn_graph_undirected_nonzero": int(knn.count_nonzero()),
        "observed_scores_check_max_abs_error": error,
        "spatialdm_projection_vs_package_max_abs_error": official_error,
        "permutations": args.permutations,
        "generator": "numpy.random.default_rng / PCG64",
        "draw_order": "per stratum, independently across rows" if args.block_span else "per row, then stratum",
        "seed": args.seed,
        "null": "Coordinates, strata membership, candidate list, and ligand profile fixed. One shared random receiver-role row map per iteration, sampled within strata, applied across all receptor genes and methods. The null preserves the multigene profiles and each stratum's multiset of receptor values, but not finer spatial structure within strata. Empirical effects are conditional and exploratory in one annotated section.",
        "permutation_strata": "Tissue domain × fixed coordinate grid" if args.block_span else "Tissue domain",
        "block_span_in_coordinate_units": args.block_span,
        "block_grid_origin": [0, 0] if args.block_span else None,
        "permutation_strata_count": len(groups),
        "spots_in_singleton_strata": sum(len(group) == 1 for group in groups),
        "permutation_seed_and_group_map_sha256": sha256(maps.tobytes()).hexdigest(),
        "upper_tail": "Plus-one count, numerical tie tolerance 1e-12.",
        "multiple_testing": "Benjamini–Hochberg correction separately across retained candidates within each method.",
        "versions": {key: metadata.version(key) for key in ("numpy", "scipy", "numba", "pandas", "spatialdm", "anndata")},
        "method_summary": {
            name: {
                "min_raw_P": float(group.empirical_P.min()),
                "min_BH": float(group.BH_within_method.min()),
                "BH_below_0_05": int((group.BH_within_method < 0.05).sum()),
                "observed_below_null_median": int((group.observed_score < group.null_median).sum()),
            }
            for name, group in result.groupby("method")
        },
        "elapsed_sec": round(perf_counter() - started, 3),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["raw", "processed"], required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--spots", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--spatialdm-deps", type=Path, help="Optional SpatialDM dependency directory.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--permutations", type=int, default=999)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--min-genes", type=int, default=200)
    parser.add_argument("--min-spots", type=int, default=10)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--block-span", type=float)
    parser.add_argument("--fixed-qc", type=Path)
    main(parser.parse_args())
