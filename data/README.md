# Analysis inputs and source data

## Files included here

| File or directory | Contents |
| --- | --- |
| Source_data.zip | The manuscript source tables for Figs. 2–6, Figs. S1–S2 and Table 1. The archive contains realization-level ranking metrics, candidate-level maize scores and permutation P and BH q values, spot annotations and the accession-mapping table. |
| verification/ | Candidate scores from every simulated mask and coupling condition. The maize expression-feature table contains the lower endpoint detection fraction and the geometric mean of the endpoints' average log-normalized abundances for each of the 180 pairs in each section. |
| simulation/ | Candidate rosters, common coordinates, the design B protocol, and SHA-256 records of the 20 original matrices and the common masks. |
| maize/ | Fixed candidate panels, the two ordered annotation files, the archived FNN neighbor lists, native PlantCellChat verification inputs and scores, and independent literature context for the binding evidence. |
| Fig1_R2_Study_Workflow.png | The supplied final workflow artwork. The figure script generates its RGB TIFF from this image. |

## Frozen simulation matrices

The accompanying R2-Simulation-Inputs.zip contains ten H5AD matrices per design. Design A has 665 spots per matrix. The scorer selects the 496 shared evaluation spots in their archived order. Design B contains those 496 spots. Both designs have 18,266 gene columns. The input archive also holds the source scaffold, candidate rosters and generation specifications. The Arabidopsis scaffold was reused through PlantCCC and derives from [STOmicsDB STDS0000104](https://db.cngb.org/stomics/datasets/STDS0000104). The source code repository is [PlantCCC](https://github.com/z-d-z/PlantCCC).

## Published maize atlas files

The public inputs come from the [developing maize ear atlas](https://db.cngb.org/stomics/mdesta/) and STOmicsDB accession [STDS0000236](https://db.cngb.org/stomics/datasets/STDS0000236). The two section accessions are STSP0007368 and STSP0007369. Download the four original files at the URLs in `config/maize_runs.json` and retain their filenames. The larger files are the released processed H5ADs. The source files can be stored flat in an `atlas` folder or in `rep3_STSP0007368` and `rep4_STSP0007369` folders under that root.

The measured condition uses the GEM's integer `MIDCount` values. The published imputed condition uses the fractional `layers/raw_count` representation in the processed H5AD. Spot and candidate eligibility are set on the measured count input. The annotation CSVs reproduce the original row orders. The manifest records SHA-256 for the four atlas inputs, each annotation and prior, and the archived permutation maps.

The main panel consists of 180 shared directed [PlantPhoneDB](https://github.com/Jasonxu0109/PlantPhoneDB) candidates. Fig. S2 also uses a PlantCellChatDB panel. Its 985 eligible protein-pair inputs were scored, then the two equal-gene pairs were removed and BH corrections were recalculated for the 983 remaining pairs. The source [PlantCellChat repository](https://github.com/mrliuw/PlantCellChat) and the assay evidence listed in [Liu et al.](https://doi.org/10.1038/s41467-025-67634-3) should be cited when reused.
