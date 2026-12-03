"""Locate and verify the four frozen public maize atlas assets."""

import json
from pathlib import Path


REPOSITORY = Path(__file__).resolve().parents[2]
DATA = REPOSITORY / "data" / "maize"
RUNS = REPOSITORY / "config" / "maize_runs.json"
ACCESSIONS = {"rep3": "STSP0007368", "rep4": "STSP0007369"}
MAIN_PRIOR = DATA / "PlantPhoneDB_rebuilt_shared_rep3_rep4.csv"


def load_runs():
    return json.loads(RUNS.read_text(encoding="utf-8"))


def find_input(root, section, basename):
    inputs = (root / f"{section}_{ACCESSIONS[section]}" / basename, root / basename)
    for path in inputs:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Place {basename} under {root} or {inputs[0].parent}.")
