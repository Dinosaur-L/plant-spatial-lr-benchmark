"""Generate expression realisations on the supplied, fixed Arabidopsis scaffold.

No inference method or performance target enters data generation. All planned
streams are retained. The formulas and constants follow the supplied generator.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import itertools
import json
import platform
import shutil
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def matrix_hash(matrix):
    x = sp.csr_matrix(matrix).copy()
    x.sum_duplicates()
    x.eliminate_zeros()
    x.sort_indices()
    h = hashlib.sha256()
    for value in (x.shape, x.indptr, x.indices, x.data):
        h.update(np.asarray(value, dtype="<i8").tobytes())
    return h.hexdigest()


def array_hash(array, dtype="<i8"):
    a = np.asarray(array, dtype=dtype, order="C")
    h = hashlib.sha256()
    h.update(np.asarray(a.shape, dtype="<i8").tobytes())
    h.update(a.tobytes())
    return h.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")


def fixed_spec(parameters):
    return {"pairs": parameters["pairs"], "environment_grid": 80,
            "environment_lengths": [0.12, 0.08], "kernel_decay": 0.55,
            "count_modulation": 0.7, "target_mean_floor": 0.7,
            "dropout_target_cap": 0.5, "dropout_tolerance": 0.05,
            "true_ligand": {"tissue_squared_weight": 0.50,
                            "environment_squared_weight": 0.20,
                            "tissue_noise_sd": 0.25, "residual_sd": 0.30},
            "true_receptor": {"tissue_squared_weight": 0.30,
                              "environment_squared_weight": 0.20,
                              "tissue_noise_sd": 0.25, "residual_sd": 0.25},
            "confounder": {"tissue_squared_weight": 0.55,
                           "environment_squared_weight": 0.20,
                           "tissue_noise_sd": 0.30, "residual_sd": 0.30},
            "random_latent": "independent standard Gaussian vectors"}


def build_kernel(graph, hops, decay=0.55):
    degree = np.asarray(graph.sum(axis=1)).ravel()
    degree[degree == 0] = 1.0
    transition = sp.diags(1.0 / degree) @ graph
    result = sp.csr_matrix(graph.shape, dtype=float)
    power = transition.copy()
    for h in range(1, hops + 1):
        result = result + decay ** h * power
        if h < hops:
            power = power @ transition
    result = result.toarray()
    totals = result.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    return result / totals


def standardize(vector):
    return (vector - vector.mean()) / (vector.std() + 1e-9)


def expression_realisation(real, coords, cell_types, genes, specification, graph, seed_sequence):
    """Return counts and latent fields; generate every random field afresh."""
    rng = np.random.default_rng(seed_sequence)
    n_spots = real.shape[0]
    library_size = np.asarray(real.sum(axis=1)).ravel()
    library_scale = library_size / np.median(library_size)
    gene_index = {gene: i for i, gene in enumerate(genes)}

    def tissue_offset(origin, intensity=1.0, noise=0.30):
        z = np.zeros(n_spots)
        for tissue in np.unique(cell_types):
            z[cell_types == tissue] = intensity if tissue == origin else -intensity / 3
        return standardize(z + rng.normal(0, noise, n_spots))

    def environment(length):
        grid_size = 80
        xmin, xmax = coords[:, 0].min(), coords[:, 0].max()
        ymin, ymax = coords[:, 1].min(), coords[:, 1].max()
        xs = np.linspace(xmin, xmax, grid_size)
        ys = np.linspace(ymin, ymax, grid_size)
        field = rng.normal(0, 1, (grid_size, grid_size))
        diagonal = np.hypot(xmax - xmin, ymax - ymin)
        sigma = length * diagonal / max(xs[1] - xs[0], ys[1] - ys[0])
        smooth = gaussian_filter(field, sigma=sigma, mode="reflect")
        ix = np.clip(((coords[:, 0] - xmin) / (xmax - xmin) * (grid_size - 1)).astype(int), 0, grid_size - 1)
        iy = np.clip(((coords[:, 1] - ymin) / (ymax - ymin) * (grid_size - 1)).astype(int), 0, grid_size - 1)
        return standardize(smooth[iy, ix])

    def gene_stats(gene):
        values = np.asarray(real[:, gene_index[gene]].toarray()).ravel()
        return float(values.mean()), float((values == 0).mean())

    def realise_counts(latent, mean, zero_fraction):
        z = standardize(latent)
        rate = np.exp(0.7 * z)
        rate = rate / rate.mean() * max(mean, 0.7) * library_scale
        counts = rng.poisson(rate)
        target = min(zero_fraction, 0.5)
        current = float((counts == 0).mean())
        if target > current + 0.05:
            extra = (target - current) / (1.0 - current + 1e-9)
            counts = counts * ~(rng.uniform(0, 1, len(counts)) < extra)
        if np.max(counts) > np.iinfo(np.int32).max:
            raise OverflowError("A simulated count exceeds the int32 range")
        return counts.astype(np.int32)

    env_a, env_b = environment(0.12), environment(0.08)
    output = real.tolil(copy=True)
    latent_fields = {}
    interaction_fields = []
    for pair in specification["pairs"]["true_lr_pairs"]:
        ligand, receptor = pair["ligand_agi"], pair["receptor_agi"]
        z_ligand = (np.sqrt(0.50) * tissue_offset(pair["ligand_tissue"], 1.0, 0.25)
                    + np.sqrt(0.20) * env_a + rng.normal(0, 0.30, n_spots))
        kernel = build_kernel(graph, pair["sigma_hops"])
        interaction = standardize(kernel @ z_ligand)
        z_receptor = (np.sqrt(0.30) * tissue_offset(pair["receptor_tissue"], 1.0, 0.25)
                      + np.sqrt(0.20) * env_b
                      + np.sqrt(pair["gamma2"]) * interaction
                      + rng.normal(0, 0.25, n_spots))
        for gene, latent in ((ligand, z_ligand), (receptor, z_receptor)):
            mean, dropout = gene_stats(gene)
            output[:, gene_index[gene]] = realise_counts(latent, mean, dropout).reshape(-1, 1)
            latent_fields[gene] = latent
        interaction_fields.append(interaction)

    for pair in specification["pairs"]["confounder_pairs"]:
        z_ligand = (np.sqrt(0.55) * tissue_offset(pair["ligand_tissue"], 1.0, 0.30)
                    + np.sqrt(0.20) * env_a + rng.normal(0, 0.30, n_spots))
        z_receptor = (np.sqrt(0.55) * tissue_offset(pair["receptor_tissue"], 1.0, 0.30)
                      + np.sqrt(0.20) * env_b + rng.normal(0, 0.30, n_spots))
        for gene, latent in ((pair["ligand_agi"], z_ligand), (pair["receptor_agi"], z_receptor)):
            mean, dropout = gene_stats(gene)
            output[:, gene_index[gene]] = realise_counts(latent, mean, dropout).reshape(-1, 1)
            latent_fields[gene] = latent

    for pair in specification["pairs"]["random_pairs"]:
        z_ligand, z_receptor = rng.normal(0, 1, n_spots), rng.normal(0, 1, n_spots)
        for gene, latent in ((pair["ligand_agi"], z_ligand), (pair["receptor_agi"], z_receptor)):
            mean, dropout = gene_stats(gene)
            output[:, gene_index[gene]] = realise_counts(latent, mean, dropout).reshape(-1, 1)
            latent_fields[gene] = latent
    output = output.tocsr().astype(np.int32)
    output.eliminate_zeros()
    output.sort_indices()
    return output, latent_fields, np.column_stack([env_a, env_b]), np.column_stack(interaction_fields)


def run(source_dir, destination, master_seed=20261112, count=10):
    source_dir, destination = Path(source_dir).resolve(), Path(destination).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Output must be a new or empty directory: {destination}")
    source_h5ad = source_dir / "semisim_plant_svca.h5ad"
    if not source_h5ad.exists():
        source_h5ad = source_dir / "real_backbone.h5ad"
    source_generator = source_dir / "generate_semisim.py"
    if not source_generator.exists():
        source_generator = source_dir / "generate_semisim_original.py"
    source_parameters = source_dir / "simulation_parameters.json"
    source_truth = source_dir / "ground_truth.csv"
    source_graph = source_dir / "neighbor_graph.npz"
    parent = ad.read_h5ad(source_h5ad)
    real = sp.csr_matrix(parent.layers["real_counts"] if "real_counts" in parent.layers else parent.X).astype(np.int32)
    real.eliminate_zeros()
    real.sort_indices()
    coords = np.asarray(parent.obsm["spatial"], dtype=float).copy()
    genes = parent.var_names.astype(str).tolist()
    cell_types = parent.obs["cell_type"].astype(str).to_numpy()
    parameters = json.loads(source_parameters.read_text(encoding="utf-8"))
    specification = fixed_spec(parameters)
    truth = pd.read_csv(source_truth)
    graph = sp.load_npz(source_graph).tocsr()
    if graph.shape != (real.shape[0], real.shape[0]):
        raise ValueError("Graph and expression matrix have different dimensions")
    if len(set(parent.obs_names)) != real.shape[0] or len(set(genes)) != real.shape[1]:
        raise ValueError("Spot and gene identifiers must be unique")
    if len(truth) != 15 or truth.role.value_counts().to_dict() != {"true_lr": 5, "confounder": 5, "random": 5}:
        raise ValueError("Expected five candidates in each benchmark class")
    benchmark_genes = [gene for _, row in truth.iterrows() for gene in (row.ligand_agi, row.receptor_agi)]
    if len(set(benchmark_genes)) != 30:
        raise ValueError("Expected 30 distinct benchmark genes")
    lookup = {gene: i for i, gene in enumerate(genes)}
    benchmark_indices = [lookup[g] for g in benchmark_genes]
    background_mask = np.ones(real.shape[1], dtype=bool)
    background_mask[benchmark_indices] = False
    background_hash = matrix_hash(real[:, background_mask])
    candidates = [{"ligand": str(r.ligand_agi), "receptor": str(r.receptor_agi), "role": str(r.role)}
                  for _, r in truth.iterrows()]
    fixed_annotations = {"spot_ids": parent.obs_names.astype(str).tolist(), "cell_type": cell_types.tolist(),
                         "gene_ids": genes}
    versions = {name: importlib.metadata.version(name) for name in
                ["anndata", "numpy", "scipy", "pandas", "h5py"]}
    versions["python"] = platform.python_version()
    children = np.random.SeedSequence(master_seed).spawn(count)
    plan = [{"replicate": f"replicate_{i + 1:02}", "entropy": int(child.entropy),
             "spawn_key": list(child.spawn_key), "bit_generator": "PCG64"}
            for i, child in enumerate(children)]
    destination.mkdir(parents=True, exist_ok=True)
    common = destination / "common"
    provenance = destination / "source"
    audits = destination / "validation"
    for folder in (common, provenance, audits, destination / "reports", destination / "scripts"):
        folder.mkdir()
    write_json(destination / "generation_plan.json", {"generation_date": "2026-11-12", "replicates": plan,
               "selection_rule": "Retain all predeclared streams; no model performance is calculated or used for selection.",
               "fixed_specification_sha256": json_hash(specification)})
    write_json(common / "fixed_generation_specification.json", specification)
    truth.to_csv(common / "ground_truth.csv", index=False)
    pd.DataFrame({"ligand": truth.ligand_agi, "receptor": truth.receptor_agi}).to_csv(common / "lr_pairs.csv", index=False)
    pd.DataFrame({"spot_id": parent.obs_names.astype(str), "x": coords[:, 0], "y": coords[:, 1],
                  "domain": cell_types}).to_csv(common / "coordinates.csv", index=False)
    pd.DataFrame({"gene_id": genes, "regenerated": ~background_mask}).to_csv(common / "gene_index.csv", index=False)
    sp.save_npz(common / "neighbor_graph.npz", graph)
    for src in (source_parameters, source_truth, source_graph):
        shutil.copy2(src, provenance / src.name)
    shutil.copy2(source_generator, provenance / "generate_semisim_original.py")
    obs = parent.obs.copy()
    for name in ["library_size_sim", "total_counts", "n_genes_by_counts"]:
        if name in obs:
            obs = obs.drop(columns=name)
    obs["library_size_real"] = np.asarray(real.sum(axis=1)).ravel().astype(np.int64)
    var = parent.var.copy()
    for name in ["n_counts", "n_cells", "overwritten_by_sim"]:
        if name in var:
            var = var.drop(columns=name)
    backbone = ad.AnnData(X=real.copy(), obs=obs.copy(), var=var.copy(), obsm={"spatial": coords.copy()})
    backbone.uns["provenance"] = {"input_layer": "real_counts", "source_h5ad_sha256": file_hash(source_h5ad),
                                  "real_counts_content_sha256": matrix_hash(real)}
    backbone.write_h5ad(provenance / "real_backbone.h5ad", compression="gzip")
    all_summaries, gene_summaries, benchmark_arrays, latent_arrays = [], [], [], []
    for i, child in enumerate(children):
        identifier = plan[i]["replicate"]
        print(f"Generating {identifier}, stream {child.spawn_key}", flush=True)
        matrix, latent, env, interaction = expression_realisation(real, coords, cell_types, genes, specification, graph, child)
        assert (matrix[:, background_mask] != real[:, background_mask]).nnz == 0
        selected = matrix[:, benchmark_indices].toarray()
        latent_array = np.column_stack([latent[gene] for gene in benchmark_genes])
        benchmark_arrays.append(selected)
        latent_arrays.append(latent_array)
        folder = destination / identifier
        folder.mkdir()
        per_obs, per_var = obs.copy(), var.copy()
        sizes = np.asarray(matrix.sum(axis=1)).ravel().astype(np.int64)
        per_obs["total_counts"] = sizes
        per_obs["library_size_sim"] = sizes
        per_obs["n_genes_by_counts"] = np.asarray((matrix > 0).sum(axis=1)).ravel().astype(np.int64)
        per_var["n_counts"] = np.asarray(matrix.sum(axis=0)).ravel().astype(np.int64)
        per_var["n_cells"] = np.asarray((matrix > 0).sum(axis=0)).ravel().astype(np.int64)
        per_var["overwritten_by_sim"] = ~background_mask
        data = ad.AnnData(X=matrix, obs=per_obs, var=per_var, obsm={"spatial": coords.copy(),
                  "benchmark_latent": latent_array, "environment_fields": env,
                  "true_pair_interaction_fields": interaction},
                  obsp={"simulation_neighbor_graph": graph.copy()})
        data.layers["real_counts"] = real.copy()
        data.layers["sim_counts"] = matrix.copy()
        data.uns["simulation"] = {"replicate": identifier, "master_seed": master_seed,
                  "spawn_key": np.asarray(child.spawn_key, dtype=np.int64), "bit_generator": "PCG64",
                  "n_true_pairs": 5, "n_confounder_pairs": 5, "n_random_pairs": 5,
                  "fixed_specification_sha256": json_hash(specification),
                  "candidate_definition_sha256": json_hash(candidates),
                  "backbone_sha256": matrix_hash(real),
                  "benchmark_gene_order": np.asarray(benchmark_genes, dtype=str),
                  "true_pair_order": np.asarray([p["ligand"] + "->" + p["receptor"] for p in specification["pairs"]["true_lr_pairs"]], dtype=str)}
        data.write_h5ad(folder / "semisim_plant_svca.h5ad", compression="gzip")
        pd.DataFrame(matrix.toarray(), index=pd.Index(parent.obs_names, name="spot_id"), columns=genes).to_csv(
            folder / "counts.csv.gz", compression={"method": "gzip", "mtime": 0})
        pd.DataFrame(selected, index=pd.Index(parent.obs_names, name="spot_id"), columns=benchmark_genes).to_csv(folder / "benchmark_gene_counts.csv")
        params = dict(plan[i], fixed_specification_sha256=json_hash(specification),
                      candidate_definition_sha256=json_hash(candidates))
        write_json(folder / "simulation_parameters.json", params)
        summary = {"replicate": identifier, "master_seed": master_seed, "spawn_key": child.spawn_key[0],
                   "n_spots": int(matrix.shape[0]), "n_genes": int(matrix.shape[1]), "n_candidates": 15,
                   "n_regenerated_genes": 30, "n_unchanged_background_genes": int(background_mask.sum()),
                   "total_counts": int(matrix.sum()), "nonzero_entries": int(matrix.nnz),
                   "mean_library_size": float(sizes.mean()), "median_library_size": float(np.median(sizes)),
                   "benchmark_total_counts": int(selected.sum()),
                   "benchmark_zero_fraction": float((selected == 0).mean()),
                   "coordinates_sha256": array_hash(coords, "<f8"), "annotations_sha256": json_hash(fixed_annotations),
                   "background_counts_sha256": background_hash, "counts_content_sha256": matrix_hash(matrix),
                   "benchmark_counts_sha256": array_hash(selected), "latent_fields_sha256": array_hash(latent_array, "<f8"),
                   "h5ad_sha256": file_hash(folder / "semisim_plant_svca.h5ad")}
        all_summaries.append(summary)
        for j, gene in enumerate(benchmark_genes):
            original = real[:, lookup[gene]].toarray().ravel()
            generated = selected[:, j]
            gene_summaries.append({"replicate": identifier, "gene_id": gene,
                "role": candidates[j // 2]["role"], "member": "ligand" if j % 2 == 0 else "receptor",
                "real_mean": float(original.mean()), "target_mean": float(max(original.mean(), 0.7)),
                "real_zero_fraction": float((original == 0).mean()),
                "target_zero_fraction": float(min((original == 0).mean(), 0.5)),
                "simulated_mean": float(generated.mean()), "simulated_zero_fraction": float((generated == 0).mean()),
                "detected_spots": int((generated > 0).sum()),
                "expression_sha256": array_hash(generated)})
        print(f"Saved {identifier}: {matrix.shape}, benchmark counts={selected.sum()}", flush=True)
    pairwise = []
    for i, j in itertools.combinations(range(count), 2):
        differences = benchmark_arrays[i] != benchmark_arrays[j]
        pairwise.append({"replicate_a": plan[i]["replicate"], "replicate_b": plan[j]["replicate"],
                         "different_entries": int(differences.sum()), "total_entries": int(differences.size),
                         "fraction_different": float(differences.mean()),
                         "genes_with_different_count_vectors": int(differences.any(axis=0).sum()),
                         "mean_absolute_count_difference": float(np.abs(benchmark_arrays[i].astype(float) - benchmark_arrays[j]).mean())})
    pd.DataFrame(all_summaries).to_csv(audits / "replicate_summary.csv", index=False)
    pd.DataFrame(gene_summaries).to_csv(audits / "gene_summary.csv", index=False)
    pd.DataFrame(pairwise).to_csv(audits / "pairwise_expression_differences.csv", index=False)
    assert len({r["benchmark_counts_sha256"] for r in all_summaries}) == count
    assert all(p["genes_with_different_count_vectors"] == 30 for p in pairwise)
    assert len({r["latent_fields_sha256"] for r in all_summaries}) == count
    write_json(destination / "provenance.json", {"collection": "Ten expression realisations on a fixed Arabidopsis tissue scaffold",
        "source_directory": str(source_dir), "source_h5ad_sha256": file_hash(source_h5ad),
        "source_generator_sha256": file_hash(source_generator), "source_truth_sha256": file_hash(source_truth),
        "source_parameters_sha256": file_hash(source_parameters), "source_graph_sha256": file_hash(source_graph),
        "software": versions, "master_seed": master_seed, "replicate_count": count,
        "real_backbone_content_sha256": matrix_hash(real), "generation_complete": True,
        "biological_sections": 1, "geometry_realisations": 1, "expression_realisations": count,
        "performance_evaluation": "not performed in this data-generation collection"})
    requirements = "\n".join(f"{name}=={version}" for name, version in versions.items() if name != "python") + "\n"
    (destination / "requirements.txt").write_text(requirements, encoding="utf-8")
    shutil.copy2(__file__, destination / "scripts" / Path(__file__).name)
    print("All expression realisations generated. Independent output validation remains to run.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--master-seed", type=int, default=20261112)
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()
    run(args.source_dir, args.output, args.master_seed, args.count)
