# Comparative evaluation of ligand–receptor prioritization methods for plant spatial transcriptomics

This repository accompanies the Research revision prepared for *Plant Biotechnology Reports*. It contains the generation, method-adapter, permutation, evaluation and figure scripts for the revised comparison. Figs. 2–4 evaluate seven methods across two semi-synthetic designs. Figs. 5–6 evaluate five of those methods on the two B73 maize-ear sections using matched inputs and spatial permutation references.

| Method | Simulation | Maize | Implementation |
| --- | --- | --- | --- |
| SpatialDM | Yes | Yes | Official 0.3.1 global z-score and checked maize projection |
| Bivariate Moran’s I | Yes | Yes | Weighted, centred cross-expression statistic |
| Proximity-weighted expression | Yes | Yes | Weighted cross-expression product |
| Expression product | Yes | Yes | Mean within-spot product |
| PlantCellChat | Yes | Yes | 0.0.9 at `d730afde`, fixed-candidate adapter and checked spatial projection |
| PlantCCC | Yes | | Upstream trainer at `ec019312` with the fixed-candidate graph adapter |
| COMMOT | Yes | | Official 0.0.3, summing off-diagonal transport for each directed pair |

## Verify the manuscript results

Use Python 3.11 for scoring and verification. Commands below use PowerShell and run from the repository root unless stated otherwise.

```powershell
python -m pip install -r requirements.txt
python analysis/verify_release.py --write-associations results_reproduced/maize_expression_associations.csv
python analysis/rebuild_figures.py --output figures_reproduced
```

The verifier recomputes AUROC, AP, Recall@5 and the paired bootstrap intervals in Table 1 from the archived candidate scores. It verifies the BH adjustments, cross-section and raw-versus-imputed rank summaries, and the agreement between the Fig. 5 and Fig. 6 raw-count results. The maize association CSV reports the descriptive correlations for detection and abundance. The plotting command uses the same frozen figure-source tables, so it runs independently of model training and atlas downloads. Fig. 1 is rendered from the supplied workflow artwork.

The separate `R2-Simulation-Inputs.zip` provides the 20 frozen matrices that were scored. Verify their hashes directly against the archived record.

```powershell
python analysis/verify_release.py --simulation-inputs R2-Simulation-Inputs.zip
```

See the [input and source-data inventory](data/README.md) for the four original maize atlas files and the candidate panels.

## Recompute the simulation comparisons

Unzip `R2-Simulation-Inputs.zip` alongside this README, or adjust `$r2Input` below. Download the three pinned upstream implementations using the helper. It checks the archive or source fingerprints before preparing the files. The remaining scoring code is provided here.

```powershell
$r2Input = (Resolve-Path R2-Simulation-Inputs).Path
$r2Runs = 1..10
$r2Masks = 20,40,60,80
$env:PYTHONHASHSEED = '0'
python analysis/prepare_upstream.py plantccc
python analysis/prepare_upstream.py plantcellchat
python analysis/prepare_upstream.py commot
```

The reference scoring environment used Python 3.11.0, PyTorch 2.5.1 with CUDA 12.4, torch-geometric 2.8.1, and R 4.4.2. Install the PyTorch build suitable for the machine and torch-geometric 2.8.1 for PlantCCC. The archived R package versions are listed in `config/plantcellchat_cran_dependencies.csv`. Its direct scoring dependencies include Matrix 1.7-1, FNN 1.1.4.1, dplyr 1.2.1, tidyr 1.3.2, future 1.70.0, future.apply 1.20.2 and pbapply 1.7.4. They can be installed into the R library used by `Rscript`. The PlantCCC GPU training runs may produce small numeric differences across hardware or library builds. The frozen candidate scores retain the values used in the manuscript.

### Unmasked comparison and expression masking

All seven methods share the candidate list, the same 496 spot IDs, and a single nested masking realization at each rate for each design and replicate. Four scorers work directly on the common H5AD input. The same masks are used for PlantCellChat, PlantCCC and COMMOT.

```powershell
python analysis/simulation/run_benchmark.py --original "$r2Input/original" --alternative "$r2Input/alternative" --original-catalogue "$r2Input/audit/original/candidate_catalogue.csv" --output analysis/simulation/results
python analysis/plantcellchat/prepare_inputs.py --original "$r2Input/original" --alternative "$r2Input/alternative" --original-catalogue "$r2Input/audit/original/candidate_catalogue.csv" --rates 0 20 40 60 80
$env:PLANTCELLCHAT_DROPOUT_RATES = '0,20,40,60,80'
Push-Location analysis/plantcellchat
Rscript --vanilla run_spatial.R original @r2Runs
Rscript --vanilla run_spatial.R alternative @r2Runs
Pop-Location
python analysis/plantcellchat/summarize.py

python analysis/plantccc/run_pinned_benchmark.py --audit "$r2Input/audit" --original "$r2Input/original" --alternative "$r2Input/alternative" --out analysis/plantccc/results
foreach ($r2Rate in $r2Masks) {
  python analysis/plantccc/run_pinned_benchmark.py --audit "$r2Input/audit" --original "$r2Input/original" --alternative "$r2Input/alternative" --dropout-pct $r2Rate --out "analysis/dropout_extended/plantccc/dropout_$r2Rate"
}

python analysis/commot/run_unmasked.py --dependencies analysis/commot/upstream
python analysis/run_dropout_commot.py --dependencies analysis/commot/upstream
python analysis/assemble_model_comparison.py --commot analysis/commot/results/replicate_metrics.csv --output analysis/commot/combined
python analysis/assemble_dropout_comparison.py
```

To smoke-test the four direct scorers, add `--replicates 1 --rates 0 80` and give the output a separate name. This verifies score calculation on a small subset. The verified manuscript aggregates use all ten realizations. PlantCCC's optional CPU path requires hiding CUDA with `CUDA_VISIBLE_DEVICES=-1` and adding `--cpu`.

### Spatial coupling

The control varies the contribution of a linked ligand field to the receptor field at ρ = 0, 0.5 and 0.9. It preserves the spot and candidate identities and the within-domain raw-count multisets. The export option produces the same condition-specific input format for the three additional method adapters.

```powershell
python analysis/run_coupling_control.py --alternative "$r2Input/alternative" --out analysis/coupling_extended --export-inputs
python analysis/run_coupling_commot.py --dependencies analysis/commot/upstream

$r2Analysis = (Resolve-Path analysis).Path
$env:PLANTCELLCHAT_DROPOUT_RATES = '0'
foreach ($r2Level in @('rho_00','rho_50','rho_90')) {
  $env:PLANTCELLCHAT_INPUT_ROOT = "$r2Analysis/coupling_extended/inputs/$r2Level"
  $env:PLANTCELLCHAT_RESULT_ROOT = "$r2Analysis/coupling_extended/plantcellchat/$r2Level"
  Push-Location analysis/plantcellchat
  Rscript --vanilla run_spatial.R alternative @r2Runs
  Pop-Location
  python analysis/plantccc/run_pinned_benchmark.py --audit "$r2Input/audit" --original "$r2Input/original" --alternative "analysis/coupling_extended/inputs/$r2Level" --alternative-reference "$r2Input/alternative" --designs B --out "analysis/coupling_extended/plantccc/$r2Level"
}
Remove-Item Env:PLANTCELLCHAT_INPUT_ROOT
Remove-Item Env:PLANTCELLCHAT_RESULT_ROOT
python analysis/assemble_coupling_comparison.py
```

### Regenerate the expression inputs

The original generation environment and package pins are recorded in `analysis/generation/requirements-design-a.txt` and `config/design_b_environment_generation_authoring.json`. Use a separate Python 3.12 environment for generation.

```powershell
python -m pip install -r analysis/generation/requirements-design-a.txt
python analysis/generation/generate_design_a.py --source-dir "$r2Input/design_a_source" --output results_reproduced/design_a --master-seed 20261112 --count 10
python analysis/generation/validate_design_a.py results_reproduced/design_a
python analysis/generation/generate_design_b.py --source-h5ad "$r2Input/alternative/source/original_semisim_scaffold.h5ad" --prior "$r2Input/alternative/source/provided_PlantPhoneDB.csv" --prior-literature "$r2Input/alternative/source/provided_PlantPhoneDB_literature.csv" --original-generator "$r2Input/alternative/source/original_expression_generator.py" --output results_reproduced/design_b
```

Recomputation of the published scores can start directly with the frozen matrix archive. The design B generator preserves the original scaffold for the shared-spot validation. Its count matrices can be used in the same scoring commands.

## Recompute the maize analyses

Download the four public input files listed in [the input inventory](data/README.md). Use their original filenames. The driver checks the file hashes and regenerates the shared receptor maps using the recorded seeds and the exact strata and subject order. It reruns the four Python scorers, then the native-checked PlantCellChat projections. `--sensitivity` also executes the block-width and candidate-panel checks for Fig. S2.

```powershell
python analysis/maize/reproduce_atlas.py --atlas-root atlas --threads 8 --sensitivity
python analysis/plot_fig5_maize.py --output figures_reproduced
python analysis/plot_fig6_expression_input.py --output figures_reproduced
python analysis/maize/measure_raw_expression.py --atlas-root atlas --output results_reproduced/maize_pair_expression_features.csv
```

The directed six-neighbor weight for the expression and Moran baselines is `1 / (1 + d / m)`, where `d` is the source-to-neighbor distance and `m` is the median distance to that source spot's six neighbors. Self-edges are excluded and the matrix is averaged with its transpose. The raw expression feature script uses the existing measured maize counts. It computes the lower detection fraction for the two genes and the geometric mean of their average log-normalized abundances across the same retained spots. The association estimates summarize scores over the fixed panel, whose pairs can share endpoints.
