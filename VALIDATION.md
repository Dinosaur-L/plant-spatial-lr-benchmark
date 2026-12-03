# Release verification

The release was checked against the experimental records used for the revised manuscript.

| Check | Outcome |
| --- | --- |
| Frozen simulation matrix provenance | SHA-256 verified for all 20 supplied H5AD files. |
| Simulation generation | The two generators recreated all 20 count matrices. Spot IDs, gene order and coordinates matched the frozen matrices. Independent generation checks passed for all ten design A realizations. |
| Simulation evaluation | 280 unmasked, 1,400 masked and 420 coupling-condition metric rows were recalculated from archived candidate scores. All 28 Table 1 groups were verified, including Recall@5 and the paired 10,000-draw bootstrap intervals. |
| Raw-count and expression-input maize summaries | BH q values were recalculated for 3,600 raw permutation results and 1,800 matched raw/imputed pairs. The plotted counts and rank summaries matched at their reported precision. |
| Fig. S2 sensitivity analysis | All 48 method, section, panel and block summaries were recalculated from the archived permutation results. |
| Scoring entry points | The four direct simulation scorers matched 64 evaluation values across both designs at 0% and 80% masking. A reduced permutation run started from the rep3 GEM and reproduced all 720 observed scores for the four direct maize scorers. |
| PlantCellChat | The pinned native R scorer passed the tensor smoke test and reproduced the 15 design A realization 1 scores. The maize projection matched another 45 archived native-R values to within 10⁻¹². Both imputed maize input matrices reproduced the original 155-gene PlantCellChat input exactly. |
| COMMOT | The pinned source archive and scorer fingerprints matched. All 15 design A realization 1 scores were reproduced. |
| PlantCCC | The upstream source fingerprint matched. The fixed-candidate adapter trained and emitted candidate-level scores in a two-epoch CPU smoke test. |
| Abundance and detection | The two original raw GEMs reproduced all 360 candidate-by-section feature records. The associations were recalculated over those same candidates. |
| Figure files | The figure driver regenerated Figs. 2–6 and Figs. S1–S2 from the verified source tables and rendered the supplied Fig. 1 artwork as RGB TIFF. |

The full run settings are recorded in the README and configuration files. The release check used archived outputs to verify the manuscript's full-size summaries and new short runs to test selected scoring entry points. The original PlantCCC training runs used up to 1,000 epochs, and the original maize analyses used 9,999 receptor permutations per condition.
