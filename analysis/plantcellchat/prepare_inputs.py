"""Export label-blind inputs from the frozen H5AD simulation replicates."""

import csv
import hashlib
import json
import argparse
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix


LOCAL = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(fields)
        writer.writerows(rows)


def array_names(group):
    name = group.attrs.get("_index", "_index")
    column = group[name]
    if isinstance(column, h5py.Group):
        if column.attrs["encoding-type"] == "nullable-string-array":
            assert not column["mask"][:].any()
            return column["values"].asstr()[:]
        return column["categories"].asstr()[:][column["codes"][:]]
    return column.asstr()[:]


def extract(path, spots, candidate_genes, design, replicate, dropout_rates):
    with h5py.File(path, "r") as source:
        spot_index = {spot: idx for idx, spot in enumerate(array_names(source["obs"]))}
        gene_index = {gene: idx for idx, gene in enumerate(array_names(source["var"]))}
        row_order = [spot_index[spot] for spot in spots]
        column_order = [gene_index[gene] for gene in candidate_genes]
        layer = source["X"]
        assert isinstance(layer, h5py.Group) and layer.attrs["encoding-type"] == "csr_matrix"
        matrix = csr_matrix((layer["data"][:], layer["indices"][:], layer["indptr"][:]), shape=layer.attrs["shape"])[row_order]
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    assert np.all(matrix.data >= 0) and np.all(matrix.data == np.floor(matrix.data))
    design_number = {"original": 1, "alternative": 2}[design]
    uniform = np.random.default_rng(np.random.SeedSequence([20261202, design_number, replicate])).random(matrix.nnz)
    for rate in dropout_rates:
        retained = uniform >= rate / 100
        masked = matrix.copy()
        masked.data[~retained] = 0
        masked.eliminate_zeros()
        totals = np.asarray(masked.sum(axis=1), dtype=float).ravel()
        scale = np.divide(10000.0, totals, out=np.zeros_like(totals), where=totals > 0)
        normalized = np.log1p(masked[:, column_order].toarray() * scale[:, None])
        yield rate, normalized, totals, hashlib.sha256(np.packbits(retained).tobytes()).hexdigest()


def main(original, alternative, original_catalogue, rates, replicates):
    designs = {
        "original": (original, "semisim_plant_svca.h5ad", original_catalogue),
        "alternative": (alternative, "counts.h5ad", alternative / "common/candidate_catalogue.csv"),
    }
    coordinates_path = alternative / "common/coordinates.csv"
    coordinates = read_csv(coordinates_path)
    spots = [row["spot_id"] for row in coordinates]
    assert len(spots) == len(set(spots)) == 496
    metadata = {"coordinate_source": str(coordinates_path), "inputs": []}
    for design, (root, filename, catalogue_path) in designs.items():
        catalogue = read_csv(catalogue_path)
        assert len(catalogue) == len({row["pair_id"] for row in catalogue})
        genes = sorted({row[side] for row in catalogue for side in ("ligand", "receptor")})
        directory = LOCAL / "inputs" / design
        directory.mkdir(parents=True, exist_ok=True)
        keys = [f"pair_{i:03d}" for i in range(1, len(catalogue) + 1)]
        write_csv(directory / "candidates.csv", ["candidate_key", "ligand", "receptor"],
                  [(key, row["ligand"], row["receptor"]) for key, row in zip(keys, catalogue)])
        write_csv(directory / "evaluation_labels.csv", ["candidate_key", "pair_id", "label"],
                  [(key, row["pair_id"], row["label"]) for key, row in zip(keys, catalogue)])
        write_csv(directory / "coordinates.csv", ["spot_id", "x", "y", "domain"],
                  [(row["spot_id"], row["x"], row["y"], row["domain"]) for row in coordinates])
        for rep in replicates:
            rep_id = f"replicate_{rep:02d}"
            source = root / rep_id / filename
            source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
            for rate, normalized, totals, mask_hash in extract(source, spots, genes, design, rep, rates):
                stem = rep_id if rate == 0 else f"{rep_id}_dropout_{rate:02d}"
                write_csv(directory / f"{stem}.csv", ["spot_id", *genes],
                          ((spot, *normalized[i]) for i, spot in enumerate(spots)))
                metadata["inputs"].append({"design": design, "replicate": rep_id, "dropout_pct": rate,
                                           "mask_sha256": mask_hash, "matrix": str(source), "matrix_sha256": source_hash,
                                           "catalogue": str(catalogue_path), "spots": len(spots),
                                           "candidate_count": len(catalogue), "normalization_library_min": int(totals.min()),
                                           "normalization_library_max": int(totals.max())})
    (LOCAL / "input_provenance.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--alternative", type=Path, required=True)
    parser.add_argument("--original-catalogue", type=Path, required=True)
    parser.add_argument("--rates", type=int, nargs="+", default=[0], choices=(0, 20, 40, 60, 80))
    parser.add_argument("--replicates", type=int, nargs="+", default=list(range(1, 11)), choices=range(1, 11))
    args = parser.parse_args()
    main(args.original, args.alternative, args.original_catalogue, args.rates, args.replicates)
