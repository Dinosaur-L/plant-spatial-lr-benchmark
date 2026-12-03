"""Evaluate every shared block permutation with PlantCellChat's spatial scoring equation."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from numba import njit, prange, set_num_threads
import numpy as np
import pandas as pd
from scipy.linalg.blas import dgemm
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits

from atlas_inputs import ACCESSIONS, MAIN_PRIOR, find_input
from run_maize_comparison import digest, make_maps, read_processed, strata_for_spots
from run_plantcellchat_raw import ARCHIVE, METHOD, REFERENCE, geometry, verify_against_r


OUTPUT = ARCHIVE / "plantcellchat_processed"


def orbit_scores(ligand, receptor, groups, weights, width):
    """Evaluate only receptor placements that occur within its exchangeability stratum."""
    spots = len(ligand)
    table = np.zeros((spots, width))
    offset = 0
    for group in groups:
        n = len(group)
        binding = np.multiply.outer(ligand, receptor[group])
        hill = binding / (0.5 + binding)
        table[group, :n] = dgemm(1.0, hill, weights[:, offset:offset + n], trans_a=True)
        offset += n
    return table


@njit(cache=True, parallel=True)
def collect_draws(table, inverse_slot):
    draws = np.empty(len(inverse_slot), dtype=np.float64)
    for i in prange(len(draws)):
        accumulated = 0.0
        for source in range(table.shape[0]):
            accumulated += table[source, inverse_slot[i, source]]
        draws[i] = accumulated
    return draws


def run(section, atlas_root):
    begin = perf_counter()
    archive = ARCHIVE / f"{section}_domain_blocks200_processed_B9999"
    data = json.loads((archive / "summary.json").read_text(encoding="utf-8"))
    full_spots = pd.read_csv(archive / "spot_qc.csv")
    keep = full_spots.retained.to_numpy(bool)
    spots = full_spots.loc[keep].reset_index(drop=True)
    pairs = pd.read_csv(MAIN_PRIOR)[["pair_id", "ligand", "receptor"]]
    genes = pd.Index(sorted(set(pairs.ligand) | set(pairs.receptor)))
    path = find_input(atlas_root, section, data["input_basename"])
    if digest(path) != data["input_sha256"]:
        raise ValueError(f"The processed atlas file differs from the archived input for {section}.")
    values, libraries, detection, _ = read_processed(path, full_spots, genes)
    np.testing.assert_allclose(libraries, full_spots.input_library, rtol=2e-7, atol=1e-8)
    np.testing.assert_array_equal(detection, full_spots.detected_genes)
    pairs_expression = np.log1p(values[keep] * (10_000 / libraries[keep, None]))
    weights = geometry(spots, REFERENCE / f"{section}_neighbors.csv")
    strata = strata_for_spots(spots.domain.to_numpy(), spots[["x", "y"]].to_numpy(float), 200)
    maps, groups = make_maps(len(spots), strata, data["permutations"], data["seed"],
                            by_stratum=data["draw_order"].startswith("per stratum"))
    digest = sha256(maps).hexdigest()
    if digest != data["permutation_seed_and_group_map_sha256"]:
        raise ValueError("The block permutations do not match the shared permutation sequence.")
    ordered = np.concatenate(groups)
    width = max(len(indices) for indices in groups)
    slots = np.zeros(len(spots), dtype=np.uint8)
    for indices in groups:
        slots[indices] = np.arange(len(indices))
    inverse = np.empty(maps.shape, dtype=np.uint8)
    np.put_along_axis(inverse, maps, slots[None, :], axis=1)
    del maps
    order = np.argsort(ordered)
    weights = np.asfortranarray(weights[:, ordered])
    denominator = len(spots) * (len(spots) - 1)
    scores = np.empty((len(inverse), len(pairs)))
    tests = []
    with threadpool_limits(limits=1, user_api="blas"):
        for i, pair in enumerate(pairs.itertuples(index=False)):
            ligand = pairs_expression[:, genes.get_loc(pair.ligand)]
            receptor = pairs_expression[:, genes.get_loc(pair.receptor)]
            projected = orbit_scores(ligand, receptor, groups, weights, width)
            scores[:, i] = collect_draws(projected, inverse) / denominator
            if i in (0, len(pairs) // 2, len(pairs) - 1):
                for draw in (0, 1, 199):
                    destinations = np.empty(len(spots), dtype=np.int64)
                    for group in groups:
                        destinations[group] = group[inverse[draw, group]]
                    total = 0.0
                    columns = order[destinations]
                    for begin_row in range(0, len(spots), 256):
                        end_row = begin_row + 256
                        binding = np.multiply.outer(ligand[begin_row:end_row], receptor)
                        total += np.sum((binding / (0.5 + binding)) * weights[begin_row:end_row, columns])
                    exact = total / denominator
                    tests.append(abs(exact - scores[draw, i]))
            if (i + 1) % 15 == 0:
                print(f"PlantCellChat {section} processed: {i + 1}/{len(pairs)} pairs, {perf_counter()-begin:.0f}s", flush=True)
    if max(tests) > 1e-12 or not np.isfinite(scores).all():
        raise ValueError("The block-orbit projection disagrees with direct scoring.")
    raw, null = scores[0], scores[1:]
    pvalue = (1 + (null >= raw - 1e-12).sum(axis=0)) / len(scores)
    table = pairs.assign(section=section, expression="processed", method=METHOD, reference="domain_block",
                         observed_score=raw, observed_rank=rankdata(-raw, method="average"), empirical_P=pvalue,
                         BH_within_method=multipletests(pvalue, method="fdr_bh")[1])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT / f"{section}_processed_null.npz", observed=raw, null_scores=null,
                        pair_ids=pairs.pair_id.to_numpy(str), map_sha256=digest,
                        direct_max_abs_difference=max(tests))
    table.to_csv(OUTPUT / f"{section}_processed.csv", index=False)
    print(f"{section} PlantCellChat completed: {(table.BH_within_method < .05).sum()} passing, "
          f"direct error {max(tests):.3g}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-root", type=Path, required=True)
    parser.add_argument("--sections", choices=ACCESSIONS, nargs="+", default=list(ACCESSIONS))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    set_num_threads(args.threads)
    with threadpool_limits(limits=1):
        verify_against_r()
    for section in args.sections:
        run(section, args.atlas_root)
