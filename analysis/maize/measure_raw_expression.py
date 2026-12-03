"""Regenerate the raw detection and abundance summaries used in Note S3."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from atlas_inputs import DATA, MAIN_PRIOR, find_input, load_runs
from run_maize_comparison import digest, read_raw


def measure(atlas_root):
    pairs = pd.read_csv(MAIN_PRIOR)[["ligand", "receptor", "relation_id", "pair_id"]]
    genes = pd.Index(sorted(set(pairs.ligand) | set(pairs.receptor)))
    jobs = [run for run in load_runs() if run["panel"] == "PlantPhoneDB"
            and run["run"].endswith("_domain_raw_B9999")]
    results = []
    for run in jobs:
        section = run["section"]
        asset = find_input(atlas_root, section, run["input"])
        if digest(asset) != run["input_sha256"]:
            raise ValueError(f"Unexpected atlas input for {section}.")
        spots = pd.read_csv(DATA / f"MaizeEar_{section}_tissue_domains.csv")
        counts, libraries, detected_genes, _ = read_raw(asset, spots, genes)
        keep = (detected_genes >= 200) & (libraries > 0)
        if keep.sum() != run["retained_spots"]:
            raise ValueError(f"Spot QC differs in {section}.")
        detection = pd.Series((counts[keep] > 0).mean(axis=0), index=genes)
        abundance = pd.Series(np.log1p(counts[keep] * (10_000 / libraries[keep, None])).mean(axis=0), index=genes)
        results.append(pairs.assign(
            min_detected_fraction=np.minimum(pairs.ligand.map(detection), pairs.receptor.map(detection)),
            gmean_endpoint_mean_log_normalized=np.sqrt(pairs.ligand.map(abundance) * pairs.receptor.map(abundance)),
            panel="PlantPhoneDB", section=section,
        ))
    return pd.concat(results, ignore_index=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values = measure(args.atlas_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    values.to_csv(args.output, index=False)
