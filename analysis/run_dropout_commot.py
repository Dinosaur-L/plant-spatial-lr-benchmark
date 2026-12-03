"""Score the existing matched nonzero-mask inputs with the pinned COMMOT release."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys

import pandas as pd

from simulation.run_benchmark import RATES, sha256


DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(DIRECTORY / "commot"))
from run_unmasked import EXPECTED_PAIRS, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dependencies", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DIRECTORY / "dropout_extended" / "commot")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    source = DIRECTORY / "plantcellchat"
    inputs = source / "inputs"
    conditions = pd.DataFrame(json.loads((source / "input_provenance.json").read_text(encoding="utf-8-sig"))["inputs"])
    conditions["replicate"] = conditions["replicate"].str[-2:].astype(int)
    keys = ["design", "replicate", "dropout_pct"]
    masks = pd.read_csv(DIRECTORY / "simulation" / "results" / "mask_audit.csv").set_index(keys).sort_index()
    observed = conditions.set_index(keys).sort_index()["mask_sha256"]
    if len(observed) != 100 or not observed.equals(masks["mask_sha256"]):
        raise ValueError("Normalized inputs do not correspond to the frozen dropout masks.")

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        pending = {}
        for rate in reversed(RATES[1:]):
            for design, pair_count in EXPECTED_PAIRS.items():
                folder = args.output / design / f"dropout_{rate:02d}"
                folder.mkdir(parents=True, exist_ok=True)
                for rep in range(1, 11):
                    stem = f"replicate_{rep:02d}"
                    path = folder / f"{stem}.csv"
                    digest = sha256(inputs / design / f"{stem}_dropout_{rate:02d}.csv")
                    mask = observed.loc[(design, rep, rate)]
                    if path.exists():
                        saved = pd.read_csv(path)
                        if (len(saved) == pair_count and saved["expression_sha256"].eq(digest).all()
                                and saved["mask_sha256"].eq(mask).all()):
                            continue
                    job = (inputs, args.dependencies, design, rep, rate)
                    pending[executor.submit(score, job)] = (path, pair_count, digest, mask, design, rep, rate)

        for future in as_completed(pending):
            path, pair_count, digest, mask, design, rep, rate = pending[future]
            matrix, expression_hash = future.result()
            if len(matrix) != pair_count or expression_hash != digest:
                raise ValueError(f"Inconsistent COMMOT results for {design}, realization {rep}, mask {rate}%")
            rows = matrix.assign(dropout_pct=rate, expression_sha256=expression_hash, mask_sha256=mask)
            temporary = path.with_suffix(".pending")
            rows.to_csv(temporary, index=False)
            temporary.replace(path)
            print(f"COMMOT {design}, mask {rate}%, realization {rep:02d}: {len(rows)} candidates", flush=True)


if __name__ == "__main__":
    main()
