"""Validate saved datasets, CSV exports, fixed scaffold and reproducibility."""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import shutil
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


def main(root):
    root = Path(root).resolve()
    script = root / "scripts" / "generate_design_a.py"
    spec = importlib.util.spec_from_file_location("collection_generator", script)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    plan = json.loads((root / "generation_plan.json").read_text(encoding="utf-8"))
    config = json.loads((root / "common" / "fixed_generation_specification.json").read_text(encoding="utf-8"))
    backbone = ad.read_h5ad(root / "source" / "real_backbone.h5ad")
    real = sp.csr_matrix(backbone.X)
    coordinates = np.asarray(backbone.obsm["spatial"])
    graph = sp.load_npz(root / "source" / "neighbor_graph.npz")
    truth = pd.read_csv(root / "common" / "ground_truth.csv")
    pd.testing.assert_frame_equal(truth, pd.read_csv(root / "source" / "ground_truth.csv"))
    genes = backbone.var_names.astype(str).tolist()
    gene_index = {g: i for i, g in enumerate(genes)}
    candidate_genes = [g for _, r in truth.iterrows() for g in (r.ligand_agi, r.receptor_agi)]
    indices = [gene_index[g] for g in candidate_genes]
    mask = np.ones(len(genes), dtype=bool)
    mask[indices] = False
    candidate_records = [{"ligand": str(r.ligand_agi), "receptor": str(r.receptor_agi), "role": str(r.role)}
                         for _, r in truth.iterrows()]
    fixed_candidate_hash = generator.json_hash(candidate_records)
    expected_summary = pd.read_csv(root / "validation" / "replicate_summary.csv").set_index("replicate")
    results, matrices, hashes = [], [], []
    for item in plan["replicates"]:
        name = item["replicate"]
        print("Validating", name, flush=True)
        folder = root / name
        data = ad.read_h5ad(folder / "semisim_plant_svca.h5ad")
        x = sp.csr_matrix(data.X)
        fixed_geometry = np.array_equal(data.obsm["spatial"], coordinates)
        fixed_ids = data.obs_names.equals(backbone.obs_names) and data.var_names.equals(backbone.var_names)
        fixed_tissues = np.array_equal(data.obs.cell_type.astype(str).to_numpy(), backbone.obs.cell_type.astype(str).to_numpy())
        fixed_background = (x[:, mask] != real[:, mask]).nnz == 0
        fixed_real_layer = (sp.csr_matrix(data.layers["real_counts"]) != real).nnz == 0
        consistent_sim_layer = (sp.csr_matrix(data.layers["sim_counts"]) != x).nnz == 0
        fixed_graph = (data.obsp["simulation_neighbor_graph"] != graph).nnz == 0
        fixed_candidates = data.uns["simulation"]["candidate_definition_sha256"] == fixed_candidate_hash
        fixed_parameters = data.uns["simulation"]["fixed_specification_sha256"] == generator.json_hash(config)
        correct_stream = (int(data.uns["simulation"]["master_seed"]) == item["entropy"]
                          and np.array_equal(data.uns["simulation"]["spawn_key"], item["spawn_key"]))
        integer_nonnegative = x.dtype.kind in "iu" and bool(np.all(x.data >= 0))
        sizes = np.asarray(x.sum(axis=1)).ravel()
        qc_consistent = (np.array_equal(data.obs.total_counts, sizes)
                         and np.array_equal(data.obs.library_size_sim, sizes)
                         and np.array_equal(data.obs.n_genes_by_counts, np.asarray((x > 0).sum(axis=1)).ravel())
                         and np.array_equal(data.var.n_counts, np.asarray(x.sum(axis=0)).ravel())
                         and np.array_equal(data.var.n_cells, np.asarray((x > 0).sum(axis=0)).ravel()))
        selected = x[:, indices].toarray()
        regenerated_all = int(np.any(selected != real[:, indices].toarray(), axis=0).sum()) == 30
        export = pd.read_csv(folder / "benchmark_gene_counts.csv", index_col=0)
        small_csv_equal = (export.index.astype(str).tolist() == backbone.obs_names.astype(str).tolist()
                            and list(export.columns) == candidate_genes and np.array_equal(export.to_numpy(), selected))
        cursor, full_csv_equal = 0, True
        for chunk in pd.read_csv(folder / "counts.csv.gz", index_col=0, chunksize=128):
            end = cursor + len(chunk)
            full_csv_equal &= (list(chunk.columns) == genes
                and chunk.index.astype(str).tolist() == backbone.obs_names[cursor:end].astype(str).tolist()
                and np.array_equal(chunk.to_numpy(), x[cursor:end].toarray()))
            cursor = end
        full_csv_equal &= cursor == x.shape[0]
        seed = np.random.SeedSequence(item["entropy"], spawn_key=tuple(item["spawn_key"]))
        rerun, latent, environment, interaction = generator.expression_realisation(
            real, coordinates, backbone.obs.cell_type.astype(str).to_numpy(), genes, config, graph, seed)
        reproduced = ((rerun != x).nnz == 0
                      and np.array_equal(environment, data.obsm["environment_fields"])
                      and np.array_equal(interaction, data.obsm["true_pair_interaction_fields"])
                      and np.array_equal(np.column_stack([latent[g] for g in candidate_genes]), data.obsm["benchmark_latent"]))
        content_hash = generator.matrix_hash(x)
        recorded_hash = str(expected_summary.loc[name, "counts_content_sha256"])
        checks = {"shape_correct": x.shape == (665, 18266), "spot_and_gene_ids_fixed": fixed_ids,
                  "coordinates_identical": fixed_geometry, "tissue_annotations_identical": fixed_tissues,
                  "neighbor_graph_identical": fixed_graph, "candidate_definitions_identical": fixed_candidates,
                  "generation_parameters_identical": fixed_parameters,
                  "background_18236_genes_unchanged": fixed_background,
                  "real_count_layer_identical": fixed_real_layer, "sim_count_layer_matches_X": consistent_sim_layer,
                  "count_metadata_consistent": qc_consistent, "stream_metadata_correct": correct_stream,
                  "counts_nonnegative_integers": integer_nonnegative,
                  "all_30_genes_regenerated": regenerated_all,
                  "full_count_csv_matches_h5ad": bool(full_csv_equal),
                  "benchmark_csv_matches_h5ad": small_csv_equal,
                  "content_hash_matches_manifest": content_hash == recorded_hash,
                  "regeneration_reproduces_counts_and_latents": reproduced}
        if not all(checks.values()):
            raise AssertionError((name, {k: v for k, v in checks.items() if not v}))
        results.append({"replicate": name, **checks})
        matrices.append(selected)
        hashes.append(content_hash)
    pairwise = []
    for i, j in itertools.combinations(range(len(matrices)), 2):
        different = matrices[i] != matrices[j]
        pairwise.append({"replicate_a": results[i]["replicate"], "replicate_b": results[j]["replicate"],
            "different_entries": int(different.sum()), "fraction_different": float(different.mean()),
            "genes_with_different_count_vectors": int(different.any(axis=0).sum())})
    assert len(set(hashes)) == len(plan["replicates"])
    assert all(row["genes_with_different_count_vectors"] == 30 for row in pairwise)
    pd.DataFrame(results).to_csv(root / "validation" / "integrity_checks.csv", index=False)
    summary = {"all_checks_passed": True, "replicates_validated": len(results),
        "checks_per_replicate": len(results[0]) - 1,
        "unique_full_count_matrices": len(set(hashes)), "pairwise_comparisons": len(pairwise),
        "all_30_genes_differ_in_every_pair": True,
        "min_pairwise_fraction_different": min(x["fraction_different"] for x in pairwise),
        "max_pairwise_fraction_different": max(x["fraction_different"] for x in pairwise),
        "replicates_reproduced_from_recorded_stream": len(results),
        "biological_sections": 1, "spatial_geometries": 1, "expression_realisations": len(results),
        "conditional_replication_statement": "Independent pseudorandom expression realisations conditional on one fixed tissue scaffold, candidate set and generation law."}
    generator.write_json(root / "validation" / "validation_summary.json", summary)
    target = root / "scripts" / Path(__file__).name
    if Path(__file__).resolve() != target.resolve():
        shutil.copy2(__file__, target)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection")
    main(parser.parse_args().collection)
