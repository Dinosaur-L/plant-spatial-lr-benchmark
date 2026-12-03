"""Generate a predeclared 30-pair empirical-count / spatial-event benchmark.

The generator never imports a scoring method or uses method performance.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import shutil
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree


TRUE_PAIRS = [
    ("T01", "EPFL9", "AT4G12970", "ER", "AT2G26330", "G01", "compact", "original reference", "10.1038/nature14561"),
    ("T02", "CLE41", "AT3G24770", "PXY", "AT5G61480", "G02", "compact", "original reference", "original generator reference identity"),
    ("T03", "CLE9", "AT1G26600", "BAM1", "AT5G65700", "G03", "shifted", "original reference", "10.1038/s41477-018-0317-4"),
    ("T04", "CIF2", "AT4G34600", "SGN3", "AT4G20140", "G04", "broad", "original reference", "original generator reference identity"),
    ("T05", "PSK4", "AT3G49780", "PSKR1", "AT2G02220", "G05", "broad", "original reference", "original generator reference identity"),
    ("T06", "RALF1", "AT1G02900", "FER", "AT3G51550", "G06", "shifted", "additional literature reference", "10.1126/science.1244454"),
    ("T07", "RALF23", "AT3G16570", "FER", "AT3G51550", "G06", "shifted", "additional literature reference", "10.1126/science.aal2541"),
    ("T08", "IDA", "AT1G68765", "HAE", "AT4G28490", "G07", "broad", "additional literature reference", "10.7554/eLife.15075"),
    ("T09", "IDA", "AT1G68765", "HSL2", "AT5G65710", "G07", "broad", "additional literature reference", "IDA-HSL2 literature reference"),
    ("T10", "PROPEP1", "AT5G64900", "PEPR1", "AT1G73080", "G08", "compact", "additional literature reference", "10.1073/pnas.0603729103"),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def zscore(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / max(v.std(), 1e-12)


def event_field(xy, centers, width, rotation, amplitudes):
    c, s = np.cos(rotation), np.sin(rotation)
    rot = np.array([[c, -s], [s, c]])
    delta = (xy[:, None, :] - centers[None, :, :]) @ rot
    d2 = (delta[:, :, 0] / width) ** 2 + (delta[:, :, 1] / (1.4 * width)) ** 2
    return zscore(np.exp(-0.5 * d2) @ amplitudes)


def assign_counts(values, field, rng):
    order = np.argsort(field + rng.uniform(-1e-9, 1e-9, len(field)), kind="stable")
    out = np.zeros(len(values), dtype=np.int32)
    out[order] = np.sort(values, kind="stable")
    return out


def generate(args):
    out = Path(args.output)
    if (out / "protocol.json").exists():
        raise RuntimeError("An existing benchmark is never overwritten; use a new output directory")
    for sub in ["common", "source", "scripts", "validation", "results", "figures", "documents", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)
    src = ad.read_h5ad(args.source_h5ad)
    real = src.layers["real_counts"]
    real = real.toarray() if sparse.issparse(real) else np.asarray(real)
    real = np.asarray(real, dtype=np.int32)
    genes = src.var_names.astype(str).to_numpy()
    gi = {g: i for i, g in enumerate(genes)}
    prior = pd.read_csv(args.prior).drop_duplicates(["Ligand", "Receptor"])
    prior_lit = pd.read_csv(args.prior_literature).drop_duplicates(["Ligand", "Receptor"])
    missing = sorted({g for p in TRUE_PAIRS for g in (p[2], p[4])} - set(gi))
    if missing:
        raise ValueError(f"Reference genes missing from scaffold: {missing}")
    design_rng = np.random.default_rng(2026111401)
    true_genes = {g for p in TRUE_PAIRS for g in (p[2], p[4])}
    eligible_prior = prior[prior.Ligand.isin(gi) & prior.Receptor.isin(gi)].copy()
    eligible_prior = eligible_prior[~eligible_prior.Ligand.isin(true_genes) & ~eligible_prior.Receptor.isin(true_genes)]
    eligible_prior = eligible_prior.sort_values(["Ligand", "Receptor"]).reset_index(drop=True)
    controls, used = [], set(true_genes)
    for idx in design_rng.permutation(len(eligible_prior)):
        row = eligible_prior.iloc[idx]
        if row.Ligand == row.Receptor or row.Ligand in used or row.Receptor in used:
            continue
        controls.append((str(row.Ligand), str(row.Receptor), str(row.source)))
        used.update([str(row.Ligand), str(row.Receptor)])
        if len(controls) == 20:
            break
    if len(controls) != 20:
        raise RuntimeError("Could not construct disjoint control identities")
    records = []
    for i, p in enumerate(TRUE_PAIRS):
        pid, ls, lg, rs, rg, grp, regime, origin, ref = p
        records.append(dict(pair_id=pid, label="TRUE", ligand=lg, receptor=rg,
                            ligand_symbol=ls, receptor_symbol=rs, signal_group=grp,
                            spatial_regime=regime, identity_origin=origin, reference=ref,
                            matched_true_id=pid))
    for kind, offset, code in [("CONFOUNDER", 0, "C"), ("RANDOM", 10, "R")]:
        for i in range(10):
            lg, rg, source = controls[offset+i]
            records.append(dict(pair_id=f"{code}{i+1:02d}", label=kind, ligand=lg, receptor=rg,
                                ligand_symbol=lg, receptor_symbol=rg, signal_group="none",
                                spatial_regime="tissue background" if kind=="CONFOUNDER" else "unstructured",
                                identity_origin="provided PlantPhoneDB snapshot", reference=source,
                                matched_true_id=f"T{i+1:02d}"))
    pairs = pd.DataFrame(records)
    pairs["relation_id"] = design_rng.permutation(len(pairs))
    pairs["in_provided_prior"] = [bool(((prior.Ligand==l)&(prior.Receptor==r)).any())
                                   for l,r in pairs[["ligand","receptor"]].itertuples(index=False)]
    pairs["in_provided_literature_subset"] = [bool(((prior_lit.Ligand==l)&(prior_lit.Receptor==r)).any())
                                               for l,r in pairs[["ligand","receptor"]].itertuples(index=False)]
    target_genes = sorted(set(pairs.ligand) | set(pairs.receptor))
    target_cols = np.array([gi[g] for g in target_genes])
    bg_cols = np.array([i for i,g in enumerate(genes) if g not in target_genes])
    # This mask is computed once from unchanged genes, never from an injected signal or method score.
    qc_mask = (real[:, bg_cols] > 0).sum(1) >= 200
    raw_ids = src.obs_names.astype(str).to_numpy()
    reference = real[qc_mask].copy()
    ids = raw_ids[qc_mask]
    xy = np.asarray(src.obsm["spatial"])[qc_mask, :2].astype(float)
    domains = src.obs["cell_type"].astype(str).to_numpy()[qc_mask]
    n = len(ids)
    nn = cKDTree(xy).query(xy, k=2)[0][:, 1]
    d0 = float(np.median(nn[nn>0]))
    mu = reference.mean(0)
    detect = (reference>0).mean(0)
    template_pool = np.flatnonzero((mu>=0.15)&(mu<=3)&(detect>=0.12)&(detect<=0.55))
    template_pool = np.array([i for i in template_pool if genes[i] not in target_genes])
    if len(template_pool)<len(true_genes):
        raise ValueError("Insufficient empirical count templates")
    template_idx = design_rng.choice(template_pool, size=len(true_genes), replace=False)
    template_by_true_gene = dict(zip(sorted(true_genes), template_idx.tolist()))
    # Every control candidate matches its TRUE partner's ligand/receptor marginal count draw exactly.
    count_source = {g: g for g in true_genes}
    for row in pairs[pairs.label!="TRUE"].itertuples():
        match = pairs[pairs.pair_id==row.matched_true_id].iloc[0]
        count_source[row.ligand] = match.ligand
        count_source[row.receptor] = match.receptor
    template_rows = []
    for g in target_genes:
        tc = template_by_true_gene[count_source[g]]
        template_rows.append(dict(gene_id=g, template_gene=genes[tc],
                                  matching_source_gene=count_source[g],
                                  reference_mean=float(mu[tc]), reference_detection=float(detect[tc]),
                                  reference_variance=float(reference[:,tc].var(ddof=1))))
    pd.DataFrame(template_rows).to_csv(out/"common"/"empirical_templates.csv",index=False)
    pairs.to_csv(out/"common"/"candidate_catalogue.csv",index=False)
    pairs[["pair_id","ligand","receptor","relation_id"]].to_csv(out/"common"/"candidate_inputs.csv",index=False)
    pd.DataFrame(dict(spot_id=ids,x=xy[:,0],y=xy[:,1],domain=domains)).to_csv(out/"common"/"coordinates.csv",index=False)
    pd.DataFrame(dict(spot_id=raw_ids,retained=qc_mask,unchanged_genes_detected=(real[:,bg_cols]>0).sum(1))).to_csv(out/"validation"/"source_spot_qc.csv",index=False)
    protocol = dict(
        benchmark="Alternative spatial events with empirical count resampling",
        source_dataset="Arabidopsis leaf Stereo-seq scaffold; supplied real_counts layer; STDS0000104",
        source_spots=int(src.n_obs),analysis_spots=n,genes=int(src.n_vars),regenerated_genes=len(target_genes),
        unchanged_genes=len(bg_cols),candidates_per_class=10,replicates=10,
        master_seed=20261114,design_seed=2026111401,
        count_law="Bootstrap empirical integer count multisets; rank-assign to latent fields",
        marginal_matching="Each C/R candidate uses the exact count multisets of its preassigned T partner",
        generator_graph_use=False,generator_ligand_to_receptor_copy=False,
        event_count=4,median_nearest_spacing=d0,
        regimes={"compact":{"ligand_width_spacing":1.25,"receptor_width_spacing":1.25,"offset_spacing":0.4},
                 "shifted":{"ligand_width_spacing":1.25,"receptor_width_spacing":1.6,"offset_spacing":2.0},
                 "broad":{"ligand_width_spacing":1.25,"receptor_width_spacing":3.5,"offset_spacing":0.8}},
        ellipticity=1.4,true_event_coefficient=1.5,true_tissue_coefficient=0.4,
        true_residual_sd=0.8,confounder_tissue_coefficient=1.8,confounder_field_coefficient=0.4,
        confounder_residual_sd=0.8,
        evaluation_methods=["Expression product","Proximity-weighted expression","Bivariate Moran's I","SpatialDM",
                            "PlantCellChat","PlantCCC","COMMOT"],
        plans_parameters={"min_genes":200,"min_detected":10,"quantile":0.6,"near":6,"background_ranks":[7,18],"distance":"inverse 1+d/median","enrichment_minimum":0.1,"min_eligible":5,"min_supported":5},
        gat_parameters={"hidden":256,"heads":4,"num_layers":3,"dropout":0.1,"rel_emb_dim":16,"num_epoch":1000,"lr_rate":0.0002,"dgi_tau":0.4,"patience_limit":200,"min_stop":500,"seed":42,"graph_radius_spacing":3.5,"edge_gate":"nonzero within-gene quantile >=0.6","node_features":"50 PCs of 1000 most variable normalized genes","pair_aggregation":"mean of top 20 percent of globally min-max rescaled raw last-layer edge attention scores"},
        tasks=["TRUE versus CONFOUNDER","TRUE versus non-TRUE"],
        metrics=["AUROC","average precision (AUPRC)","Recall@10","Precision@5"],
        no_performance_selection="All 10 predeclared streams are retained, irrespective of relative method performance",
        source_sha256={"h5ad":sha(args.source_h5ad),"prior":sha(args.prior),"prior_literature":sha(args.prior_literature),"original_generator":sha(args.original_generator)},
        generator_sha256=sha(__file__),
        limitations=["simulated signal labels, not observed communication","one fixed biological section and geometry","small fixed candidate set","mechanism and candidate count change together","shared genes within TRUE modules induce candidate dependence"])
    dump(out/"protocol.json",protocol)
    (out/"protocol.sha256").write_text(sha(out/"protocol.json")+"  protocol.json\n",encoding="utf-8")
    for path, name in [(args.source_h5ad,"original_semisim_scaffold.h5ad"),
                       (args.original_generator,"original_expression_generator.py"),
                       (args.prior,"provided_PlantPhoneDB.csv"),
                       (args.prior_literature,"provided_PlantPhoneDB_literature.csv")]:
        shutil.copy2(path,out/"source"/name)
    shutil.copy2(__file__,out/"scripts"/"generate_benchmark.py")
    base = ad.AnnData(sparse.csr_matrix(reference),obs=pd.DataFrame({"cell_type":pd.Categorical(domains)},index=ids),var=pd.DataFrame(index=genes))
    base.obsm["spatial"] = xy
    base.write_h5ad(out/"source"/"reference_backbone.h5ad",compression="gzip")
    present_domains = sorted(d for d in set(domains) if (domains==d).sum()>=20)
    validation_rows, event_rows, class_qc = [], [], []
    for rep, stream in enumerate(np.random.SeedSequence(20261114).spawn(10),1):
        rng=np.random.default_rng(stream)
        generated=reference.copy()
        count_draw={g:rng.choice(reference[:,template_by_true_gene[g]],size=n,replace=True) for g in sorted(true_genes)}
        fields={}
        for grp in sorted(pairs.loc[pairs.label=="TRUE","signal_group"].unique()):
            group=pairs[(pairs.label=="TRUE")&(pairs.signal_group==grp)]
            regime=group.iloc[0].spatial_regime
            spec=protocol["regimes"][regime]
            center_idx=rng.choice(n,size=4,replace=False)
            centers=xy[center_idx]
            theta=rng.uniform(0,2*np.pi)
            angles=rng.uniform(0,2*np.pi,size=4)
            shifts=spec["offset_spacing"]*d0*np.column_stack([np.cos(angles),np.sin(angles)])
            receivers=centers+shifts
            amp=rng.uniform(0.7,1.3,size=4)
            lf=event_field(xy,centers,d0*spec["ligand_width_spacing"],theta,amp)
            rf=event_field(xy,receivers,d0*spec["receptor_width_spacing"],theta+0.3,amp)
            dom=present_domains[int(rng.integers(len(present_domains)))]
            tissue=zscore((domains==dom).astype(float))
            for g in group.ligand.unique(): fields[g]=1.5*lf+0.4*tissue+rng.normal(0,0.8,n)
            for g in group.receptor.unique(): fields[g]=1.5*rf+0.4*tissue+rng.normal(0,0.8,n)
            for e in range(4):
                event_rows.append(dict(replicate=rep,group=grp,regime=regime,event=e+1,
                                       sender_x=centers[e,0],sender_y=centers[e,1],
                                       receiver_x=receivers[e,0],receiver_y=receivers[e,1],
                                       ligand_width=d0*spec["ligand_width_spacing"],
                                       receptor_width=d0*spec["receptor_width_spacing"],background_domain=dom))
        for row in pairs[pairs.label!="TRUE"].itertuples():
            if row.label=="CONFOUNDER":
                dom=present_domains[int(rng.integers(len(present_domains)))]
                tissue=zscore((domains==dom).astype(float))
                for g in [row.ligand,row.receptor]:
                    centers=xy[rng.choice(n,4,replace=False)]
                    nuisance=event_field(xy,centers,2*d0,rng.uniform(0,2*np.pi),np.ones(4))
                    fields[g]=1.8*tissue+0.4*nuisance+rng.normal(0,0.8,n)
            else:
                for g in [row.ligand,row.receptor]: fields[g]=rng.normal(size=n)
        for g in target_genes:
            generated[:,gi[g]]=assign_counts(count_draw[count_source[g]],fields[g],rng)
        repdir=out/f"replicate_{rep:02d}";repdir.mkdir()
        a=base.copy();a.X=sparse.csr_matrix(generated)
        a.layers["sim_counts"]=a.X.copy()
        a.obs["total_counts"]=generated.sum(1)
        a.obs["n_genes_by_counts"]=(generated>0).sum(1)
        a.uns["benchmark"]="spatial_events_empirical_counts"
        a.uns["master_seed"]=20261114;a.uns["spawn_key"]=rep-1
        a.var["regenerated"]=np.isin(genes,target_genes)
        a.write_h5ad(repdir/"counts.h5ad",compression="gzip")
        pd.DataFrame(generated[:,target_cols],index=ids,columns=target_genes).to_csv(repdir/"candidate_gene_counts.csv",index_label="spot_id")
        np.savez_compressed(repdir/"latent_fields.npz",fields=np.column_stack([fields[g] for g in target_genes]),genes=np.array(target_genes))
        checks={"background_unchanged":bool(np.array_equal(generated[:,bg_cols],reference[:,bg_cols])),
                "all_counts_integer_nonnegative":bool((generated>=0).all()),
                "all_spots_pass_common_qc":bool(((generated>0).sum(1)>=200).all()),
                "all_target_genes_detected_at_least_10":bool(((generated[:,target_cols]>0).sum(0)>=10).all())}
        for i in range(10):
            tr=pairs.iloc[i];cr=pairs.iloc[10+i];rr=pairs.iloc[20+i]
            for side in ["ligand","receptor"]:
                checks[f"marginal_match_{side}_{i+1}"]=bool(np.array_equal(np.sort(generated[:,gi[tr[side]]]),np.sort(generated[:,gi[cr[side]]]))) and bool(np.array_equal(np.sort(generated[:,gi[tr[side]]]),np.sort(generated[:,gi[rr[side]]])))
        if not all(checks.values()): raise AssertionError(checks)
        dump(repdir/"integrity_checks.json",checks)
        validation_rows.append(dict(replicate=rep,spawn_key=rep-1,spots=n,genes=len(genes),
                                    count_sum=int(generated.sum()),candidate_count_sum=int(generated[:,target_cols].sum()),
                                    candidate_zero_fraction=float((generated[:,target_cols]==0).mean()),
                                    library_correlation=float(np.corrcoef(reference.sum(1),generated.sum(1))[0,1]),
                                    checks_passed=len(checks),h5ad_sha256=sha(repdir/"counts.h5ad")))
        for row in pairs.itertuples():
            for side,g in [("ligand",row.ligand),("receptor",row.receptor)]:
                v=generated[:,gi[g]]
                class_qc.append(dict(replicate=rep,pair_id=row.pair_id,label=row.label,side=side,gene=g,
                                     mean=float(v.mean()),detection=float((v>0).mean()),variance=float(v.var(ddof=1))))
        print(f"Generated {rep}/10; {n} spots, {len(target_genes)} regenerated genes; {len(checks)} checks passed",flush=True)
    pd.DataFrame(validation_rows).to_csv(out/"validation"/"replicate_integrity.csv",index=False)
    pd.DataFrame(event_rows).to_csv(out/"common"/"spatial_events.csv",index=False)
    pd.DataFrame(class_qc).to_csv(out/"validation"/"candidate_marginals.csv",index=False)
    dump(out/"source"/"provenance.json",dict(source_h5ad=str(args.source_h5ad),original_generator=str(args.original_generator),
                                               prior=str(args.prior),prior_literature=str(args.prior_literature),
                                               hashes=protocol["source_sha256"],python=sys.version,platform=platform.platform()))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for x in ["source-h5ad","prior","prior-literature","original-generator","output"]: ap.add_argument("--"+x,required=True)
    generate(ap.parse_args())
