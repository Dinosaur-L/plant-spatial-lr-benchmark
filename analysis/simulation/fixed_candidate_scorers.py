"""Fixed-candidate baseline, SpatialDM and graph inputs used in the benchmark."""

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA


def six_neighbor_graph(xy):
    distances, indices = cKDTree(xy).query(xy, k=20)
    n = len(xy)
    neighbors = np.stack([indices[i, indices[i] != i][:6] for i in range(n)])
    distances = np.stack([distances[i, indices[i] != i][:6] for i in range(n)])
    local_median = np.median(distances, axis=1)
    weights = 1 / (1 + distances / np.maximum(local_median[:, None], 1e-12))
    directed = sparse.csr_matrix(
        (weights.ravel(), (np.repeat(np.arange(n), 6), neighbors.ravel())), shape=(n, n)
    )
    return (directed + directed.T) * 0.5


def basic_scores(norm, genes, xy, pairs):
    lookup = {gene: column for column, gene in enumerate(genes)}
    graph = six_neighbor_graph(xy)
    weight_sum = float(graph.sum())
    results = {method: [] for method in ("Expression product", "Expression + proximity", "Bivariate Moran")}
    for pair in pairs.itertuples(index=False):
        ligand = norm[:, lookup[pair.ligand]]
        receptor = norm[:, lookup[pair.receptor]]
        results["Expression product"].append(float(np.mean(ligand * receptor)))
        results["Expression + proximity"].append(float(ligand @ (graph @ receptor) / weight_sum))
        ligand_centered = ligand - ligand.mean()
        receptor_centered = receptor - receptor.mean()
        norm_product = float(np.sqrt((ligand_centered @ ligand_centered) * (receptor_centered @ receptor_centered)))
        moran = 0.0
        if norm_product > 0:
            moran = float(len(xy) / weight_sum * (ligand_centered @ (graph @ receptor_centered)) / norm_product)
        results["Bivariate Moran"].append(moran)
    return results


def spatialdm_scores(norm, genes, xy, pairs, d0):
    import spatialdm as sdm

    needed = sorted(set(pairs.ligand) | set(pairs.receptor))
    lookup = {gene: column for column, gene in enumerate(genes)}
    a = ad.AnnData(norm[:, [lookup[gene] for gene in needed]], var=pd.DataFrame(index=needed))
    a.obsm["spatial"] = xy
    ids = pairs.pair_id.to_numpy()
    a.uns["ligand"] = pd.DataFrame({"Ligand0": pairs.ligand.to_numpy()}, index=ids)
    a.uns["receptor"] = pd.DataFrame({"Receptor0": pairs.receptor.to_numpy()}, index=ids)
    a.uns["geneInter"] = pd.DataFrame({"annotation": ["Secreted Signaling"] * len(ids)}, index=ids)
    a.uns["mean"] = "algebra"
    sdm.weight_matrix(a, l=2 * d0, cutoff=0.1, n_nearest_neighbors=6, single_cell=True)
    sdm.spatialdm_global(a, n_perm=1000, method="z-score", nproc=1)
    table = a.uns["global_res"].loc[ids].copy()
    values = table["z"].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("SpatialDM generated a nonfinite ranking score.")
    return values, table


def tie_aware_top(positive, scores, k):
    remaining = float(min(k, len(positive)))
    hits = 0.0
    for value in np.sort(np.unique(scores))[::-1]:
        group = scores == value
        take = min(remaining, float(group.sum()))
        hits += take * float(positive[group].sum()) / float(group.sum())
        remaining -= take
        if remaining <= 0:
            break
    return hits


def gat_graph(norm, quantiles, genes, xy, pairs, d0):
    import torch
    from torch_geometric.data import Data

    lookup = {gene: column for column, gene in enumerate(genes)}
    neighbors = cKDTree(xy).query_ball_point(xy, r=3.5 * d0)
    rows = []
    attributes = []
    pair_ids = []
    for pair in pairs.itertuples(index=False):
        li = lookup[pair.ligand]
        ri = lookup[pair.receptor]
        for sender in np.flatnonzero(quantiles[:, li] >= 0.6):
            for receiver in neighbors[sender]:
                if sender == receiver or quantiles[receiver, ri] < 0.6:
                    continue
                distance = float(np.linalg.norm(xy[sender] - xy[receiver]))
                rows.append((sender, receiver))
                attributes.append((1 / (1 + distance / d0), norm[sender, li] * norm[receiver, ri], int(pair.relation_id)))
                pair_ids.append(pair.pair_id)

    order = np.argsort(np.var(norm, axis=0), kind="stable")[-1000:]
    features = norm[:, order]
    features = (features - features.mean(0)) / np.maximum(features.std(0), 1e-6)
    pca = PCA(n_components=50, svd_solver="randomized", random_state=42)
    features = pca.fit_transform(features).astype(np.float32)
    features = (features - features.mean(0)) / np.maximum(features.std(0), 1e-6)
    edge_attributes = np.asarray(attributes, np.float32)
    if len(edge_attributes):
        edge_attributes[:, 1] /= max(float(edge_attributes[:, 1].max()), 1e-12)
    graph = Data(x=torch.tensor(features), edge_index=torch.tensor(np.asarray(rows).T, dtype=torch.long),
                 edge_attr=torch.tensor(edge_attributes))
    return graph, np.array(pair_ids), float(pca.explained_variance_ratio_.sum())
