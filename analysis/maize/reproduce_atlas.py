"""Run the original four maize scorers and the matched PlantCellChat analysis."""

from argparse import ArgumentParser, Namespace
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from atlas_inputs import ACCESSIONS, DATA, find_input, load_runs
from run_maize_comparison import digest, main as score_four
from summarize_two_section_runs import adjust_bh


HERE = Path(__file__).resolve().parent
MAIN = "PlantPhoneDB"
PRIMARY = {"domain_raw_B9999", "domain_blocks200_raw_B9999", "domain_blocks200_processed_B9999"}


def score_run(job, atlas_root, spatialdm_deps, threads):
    output = HERE / job["folder"] / job["run"]
    section = job["section"]
    asset = find_input(atlas_root, section, job["input"])
    if (output / "summary.json").exists():
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        for key in ("input_sha256", "spot_reference_sha256", "prior_sha256", "retained_spots", "retained_pairs"):
            if summary[key] != job[key]:
                raise ValueError(f"Existing {output} does not match the release on {key}.")
        if summary["permutation_seed_and_group_map_sha256"] != job["permutation_sha256"]:
            raise ValueError(f"Existing {output} used different permutation maps.")
        if not (output / "candidate_scores.csv").is_file() or not (output / "permutation_scores.npz").is_file():
            raise FileNotFoundError(f"Incomplete previous run: {output}")
        return
    if digest(asset) != job["input_sha256"]:
        raise ValueError(f"Unexpected SHA-256 for {asset}. See the atlas input manifest.")
    qc = output.parent / f"{section}_domain_blocks200_raw_B9999" if job["expression"] == "processed" else None
    score_four(Namespace(
        mode=job["expression"], input=asset, output=output,
        spots=DATA / f"MaizeEar_{section}_tissue_domains.csv", prior=DATA / job["candidate_file"],
        spatialdm_deps=spatialdm_deps, permutations=job["permutations"],
        seed=job["seed"], min_genes=200, min_spots=10, threads=threads,
        block_span=job["block_span"], fixed_qc=qc,
    ))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if summary["permutation_seed_and_group_map_sha256"] != job["permutation_sha256"]:
        raise ValueError(f"The realized permutation maps differ from the release in {output}.")


def summarize_sensitivity(jobs):
    for panel in (MAIN, "PlantCellChatDB"):
        selected = [job for job in jobs if job["panel"] == panel and job["expression"] == "raw"]
        records = []
        for job in selected:
            folder = HERE / job["folder"]
            frame = pd.read_csv(folder / job["run"] / "candidate_scores.csv")
            if panel != MAIN:
                frame = frame.loc[frame.ligand.ne(frame.receptor)].copy()
                frame["BH_within_method"] = frame.groupby("method")["empirical_P"].transform(adjust_bh)
            for method, pairs in frame.groupby("method"):
                records.append({
                    "section": job["section"], "method": method,
                    "block_coordinate_units": job["block_span"],
                    "null": "domain" if job["block_span"] is None else f"domain_blocks{int(job['block_span'])}",
                    "tested_pairs": len(pairs), "spots": job["retained_spots"],
                    "minimum_BH": pairs.BH_within_method.min(),
                    "BH_below_0_05": pairs.BH_within_method.lt(0.05).sum(),
                })
        if records:
            filename = "raw_spatial_block_sensitivity.csv" if panel == MAIN else "raw_distinct_genes_method_summary.csv"
            pd.DataFrame(records).to_csv(folder / filename, index=False)


def main(args):
    jobs = []
    for job in load_runs():
        primary = job["panel"] == MAIN and job["run"][5:] in PRIMARY
        if job["section"] in args.sections and (primary or args.sensitivity):
            jobs.append(job)
    for job in sorted(jobs, key=lambda item: item["expression"] == "processed"):
        score_run(job, args.atlas_root, args.spatialdm_deps, args.threads)
    if args.sensitivity:
        summarize_sensitivity(jobs)
    if args.four_only:
        return
    for script, section_flag, root_flag in (
        ("run_plantcellchat_raw.py", "--section", "--raw-root"),
        ("run_plantcellchat_processed.py", "--sections", "--atlas-root"),
    ):
        subprocess.run([sys.executable, str(HERE / script), root_flag, str(args.atlas_root),
                        "--threads", str(args.threads), section_flag, *args.sections], check=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-root", type=Path, required=True)
    parser.add_argument("--sections", nargs="+", choices=ACCESSIONS, default=list(ACCESSIONS))
    parser.add_argument("--spatialdm-deps", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--sensitivity", action="store_true", help="Also run the Fig. S2 panel and block settings.")
    parser.add_argument("--four-only", action="store_true", help="Skip PlantCellChat.")
    main(parser.parse_args())
