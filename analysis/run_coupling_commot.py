"""Run the pinned COMMOT scorer on the shared coupling-condition inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys

import pandas as pd

from run_coupling_control import COUPLING_LEVELS, level_directory


DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(DIRECTORY / "commot"))
from run_unmasked import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dependencies", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=DIRECTORY / "coupling_extended")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    manifest = pd.read_csv(args.root / "input_hashes.csv").set_index(["rho", "replicate"])
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        pending = {}
        for rho in COUPLING_LEVELS:
            level = level_directory(rho)
            result_dir = args.root / "commot" / level
            result_dir.mkdir(parents=True, exist_ok=True)
            for replicate in range(1, 11):
                path = result_dir / f"replicate_{replicate:02d}.csv"
                expected = manifest.loc[(rho, replicate), "expression_sha256"]
                if path.exists():
                    saved = pd.read_csv(path)
                    if len(saved) == 30 and saved["expression_sha256"].eq(expected).all():
                        continue
                job = (args.root / "inputs" / level, args.dependencies, "alternative", replicate)
                pending[executor.submit(score, job)] = (rho, replicate, path, expected)

        for future in as_completed(pending):
            rho, replicate, path, expected = pending[future]
            data, observed = future.result()
            if observed != expected or len(data) != 30:
                raise ValueError(f"Mismatched fixed inputs for rho={rho:g}, realization {replicate:02d}")
            temporary = path.with_suffix(".pending")
            data.assign(rho=rho, expression_sha256=observed).to_csv(temporary, index=False)
            temporary.replace(path)
            print(f"COMMOT rho={rho:g}, replicate {replicate:02d}: {len(data)} candidates", flush=True)


if __name__ == "__main__":
    main()
