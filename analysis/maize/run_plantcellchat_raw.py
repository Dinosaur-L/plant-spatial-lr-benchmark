"""Score the PlantCellChat spatial statistic on the shared raw-count maize null maps."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from numba import njit, prange, set_num_threads
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits

from atlas_inputs import DATA, find_input
from run_maize_comparison import digest, make_maps, read_raw, strata_for_spots


DIRECTORY = Path(__file__).resolve().parent
ARCHIVE = DIRECTORY / "two_sections_plantphonedb_180"
OUTPUT = ARCHIVE / "plantcellchat_raw"
REFERENCE = DATA / "plantcellchat_reference"
SECTIONS = {"rep3": "STSP0007368", "rep4": "STSP0007369"}
REFERENCES = {"domain": "domain_raw_B9999", "domain_block": "domain_blocks200_raw_B9999"}
METHOD = "PlantCellChat spatial (fixed candidates)"


def geometry(spots, neighbor_file):
    neighbors = pd.read_csv(neighbor_file)
    if not neighbors["spot_id"].equals(spots["spot_id"].reset_index(drop=True)):
        raise ValueError("FNN geometry and expression have different spot order.")
    nn = neighbors[[f"nn{i}" for i in range(1, 6)]].to_numpy(int) - 1
    xy = spots[["x", "y"]].to_numpy(float)
    source = np.arange(len(xy))[:, None]
    if np.any(nn < 0) or np.any(nn >= len(xy)) or np.any(nn == source) or np.any(np.diff(np.sort(nn), axis=1) == 0):
        raise ValueError("Invalid directed five-nearest-neighbor geometry.")
    weights = cdist(xy, xy)
    np.fill_diagonal(weights, np.inf)
    if np.any(weights <= 0):
        raise ValueError("Duplicate coordinates in PlantCellChat input.")
    np.divide(10.0, weights, out=weights)
    weights[source, nn] = 1.0
    return weights


def project(ligand, receptor, weights):
    senders = np.flatnonzero(ligand > 0)
    sources = np.flatnonzero(receptor > 0)
    binding = ligand[senders, None] * receptor[sources]
    hill = binding / (0.5 + binding)
    # Each row gives the total signal from all senders if this original
    # receptor expression value is assigned to a particular destination spot.
    projected = np.ascontiguousarray(hill.T @ weights[senders])
    return senders, sources, hill, projected


@njit(cache=True, parallel=True)
def score_projection(projection, receptor_spots, inverse_maps):
    values = np.empty(len(inverse_maps), dtype=np.float64)
    for draw in prange(len(inverse_maps)):
        acc = 0.0
        for source in range(len(receptor_spots)):
            destination = inverse_maps[draw, receptor_spots[source]]
            acc += projection[source, destination]
        values[draw] = acc
    return values


def verify_against_r():
    """Compare the same equation and FNN neighbors to archived native R results."""
    reference = pd.read_csv(REFERENCE / "candidate_scores.csv")
    differences = []
    for design in ("original", "alternative"):
        inputs = REFERENCE / "inputs" / design
        xy = pd.read_csv(inputs / "coordinates.csv")
        table = pd.read_csv(inputs / "candidates.csv")
        expression = pd.read_csv(inputs / "replicate_01.csv", index_col=0)
        if not np.array_equal(expression.index, xy["spot_id"]):
            raise ValueError("Verification spot order differs from native R input.")
        weights = geometry(xy, REFERENCE / f"{design}_verification_neighbors.csv")
        expected = reference.query("design == @design and replicate == 1 and dropout_pct == 0").set_index("candidate_key")
        for row in table.itertuples(index=False):
            _, sources, _, projection = project(expression[row.ligand].to_numpy(), expression[row.receptor].to_numpy(), weights)
            actual = projection[np.arange(len(sources)), sources].sum() / (len(xy) * (len(xy) - 1))
            differences.append(abs(actual - expected.loc[row.candidate_key, "all_distinct_mean"]))
    error = max(differences)
    if len(differences) != 45 or error > 1e-12:
        raise ValueError(f"Projected scores disagree with the native PlantCellChat scorer ({error:g}).")
    print(f"Verified {len(differences)} scores against native PlantCellChat R (max difference {error:.3g})", flush=True)
    return error


def read_section(section, raw_root):
    folder = ARCHIVE / f"{section}_domain_raw_B9999"
    original = pd.read_csv(folder / "spot_qc.csv")
    pairs = pd.read_csv(folder / "candidate_qc.csv").query("retained").drop(columns="retained").reset_index(drop=True)
    info = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    raw = find_input(raw_root, section, info["input_basename"])
    if digest(raw) != info["input_sha256"] or len(pairs) != 180 or not pairs["pair_id"].is_unique:
        raise ValueError(f"Raw counts or candidate panel changed for {section}.")
    genes = pd.Index(sorted(set(pairs["ligand"]) | set(pairs["receptor"])))
    values, library, detected, _ = read_raw(raw, original, genes)
    if not np.array_equal(library, original["input_library"]) or not np.array_equal(detected, original["detected_genes"]):
        raise ValueError(f"Raw spot coverage does not match the archived analysis in {section}.")
    kept = original["retained"].to_numpy(bool)
    spots = original.loc[kept].reset_index(drop=True)
    norm = np.log1p(values[kept] * (10_000 / library[kept, None]))
    supports = (norm > 0).sum(axis=0)
    for side in ("ligand", "receptor"):
        if not np.array_equal(supports[genes.get_indexer(pairs[side])], pairs[f"{side}_detected_spots"]):
            raise ValueError(f"The {side} detection counts do not agree in {section}.")
    return spots, pairs, genes, norm, info


def shared_maps(section, spots):
    xy = spots[["x", "y"]].to_numpy(float)
    domains = spots["domain"].to_numpy()
    inverse = np.empty((len(REFERENCES), 10000, len(spots)), dtype=np.int32)
    hashes = {}
    for i, (reference, suffix) in enumerate(REFERENCES.items()):
        info = json.loads((ARCHIVE / f"{section}_{suffix}" / "summary.json").read_text(encoding="utf-8"))
        strata = strata_for_spots(domains, xy, info["block_span_in_coordinate_units"])
        maps, _ = make_maps(len(spots), strata, info["permutations"], info["seed"],
                            by_stratum=info["draw_order"].startswith("per stratum"))
        hashes[reference] = sha256(maps).hexdigest()
        if hashes[reference] != info["permutation_seed_and_group_map_sha256"]:
            raise ValueError(f"Shared permutation maps do not match for {section}, {reference}.")
        np.put_along_axis(inverse[i], maps, np.arange(len(spots), dtype=maps.dtype)[None, :], axis=1)
    return inverse, hashes


def run_section(section, raw_root, r_error, threads):
    begin = perf_counter()
    spots, pairs, genes, norm, info = read_section(section, raw_root)
    weights = geometry(spots, REFERENCE / f"{section}_neighbors.csv")
    denominator = len(spots) * (len(spots) - 1)
    inverse, hashes = shared_maps(section, spots)
    scores = np.empty((inverse.shape[0], inverse.shape[1], len(pairs)))
    flat = inverse.reshape(-1, inverse.shape[-1])
    max_error = 0.0
    for index, (ligand, receptor) in enumerate(zip(genes.get_indexer(pairs["ligand"]), genes.get_indexer(pairs["receptor"]))):
        with threadpool_limits(limits=threads, user_api="blas"):
            senders, sources, hill, projection = project(norm[:, ligand], norm[:, receptor], weights)
        values = score_projection(projection, sources, flat).reshape(scores.shape[:2]) / denominator
        for null in range(len(REFERENCES)):
            for draw in (0, 1):
                shifted = inverse[null, draw, sources]
                direct = np.sum(hill * weights[np.ix_(senders, shifted)]) / denominator
                max_error = max(max_error, abs(direct - values[null, draw]))
        scores[:, :, index] = values
        if (index + 1) % 30 == 0:
            print(f"{section}: scored {index + 1}/{len(pairs)} pairs for both nulls", flush=True)
    if max_error > 1e-12 or not np.array_equal(scores[0, 0], scores[1, 0]) or not np.isfinite(scores).all():
        raise ValueError(f"PlantCellChat projection failed verification in {section} ({max_error:g}).")
    observed = scores[0, 0]
    tables = []
    for ref, score in zip(REFERENCES, scores):
        perm = score[1:]
        p = (1 + (perm >= observed - 1e-12).sum(axis=0)) / len(score)
        limits = np.quantile(perm, [0.025, 0.5, 0.975], axis=0)
        row = pairs.assign(section=section, reference=ref, method=METHOD,
                           observed_score=observed, observed_rank=rankdata(-observed, method="average"),
                           null_mean=perm.mean(axis=0), null_q025=limits[0], null_median=limits[1], null_q975=limits[2],
                           empirical_P=p, BH_within_method=multipletests(p, method="fdr_bh")[1])
        tables.append(row)
    table = pd.concat(tables, ignore_index=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT / f"{section}_candidate_scores.csv", index=False)
    np.savez_compressed(OUTPUT / f"{section}_permutation_scores.npz", observed=observed, null_scores=scores[:, 1:],
                        pair_ids=pairs["pair_id"].to_numpy(str), references=np.array(list(REFERENCES)))
    config = {"method": METHOD, "source_commit": "d730afde0ea1ea52f6f48c51dfcd16ddd306ecc8",
              "parameters": {"Kh": 0.5, "n": 1, "k.neighbors": 5, "n.distance": 10},
              "statistic": "Mean of the pinned PlantCellChat spatial probabilities over all ordered distinct spots.",
              "input_sha256": info["input_sha256"], "permutations_per_reference": 9999, "map_sha256": hashes,
              "native_R_max_absolute_difference": r_error, "direct_difference": max_error,
              "elapsed_sec": perf_counter() - begin}
    (OUTPUT / f"{section}_protocol.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(table.groupby("reference")["BH_within_method"].apply(lambda q: int((q < 0.05).sum())).to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--section", nargs="+", choices=SECTIONS, default=tuple(SECTIONS))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads, user_api="blas"):
        native_error = verify_against_r()
    for selected in args.section:
        run_section(selected, args.raw_root, native_error, args.threads)
