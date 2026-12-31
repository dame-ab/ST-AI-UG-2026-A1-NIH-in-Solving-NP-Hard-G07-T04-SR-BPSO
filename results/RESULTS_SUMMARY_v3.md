# Campaign v3 results (pre-registered extension)

The plan is in [`PREREGISTRATION_v3.md`](../PREREGISTRATION_v3.md). The campaign has 7,140 confirmatory runs on ten microarray datasets and two RNA-sequencing cohorts (runs 1–30, five outer folds per run). Baselines on the seven original datasets are reused from `logs_v2/`.

## Main findings

The pilot decision was NO-GO, so the reported method is SR-BPSO-ipk (`srbpso_ipk`) and the final outcome is F. All differences are SR-BPSO-ipk minus the other method, averaged over ten datasets (exact Wilcoxon signed-rank test, Holm-corrected within each family).

| Compared with | Balanced accuracy | Stability |
|---|--:|--:|
| mRMR + 3-NN | −0.140 (lower) | −0.402 (lower) |
| mRMR-BLO | −0.125 (lower) | −0.198 (lower) |
| Lasso-matched + 3-NN | −0.034 (not significant) | not tested |
| Lasso-CV + 3-NN | not tested | −0.370 (lower) |
| SVM-RFE + 3-NN | −0.146 (lower) | −0.242 (lower) |
| Stability selection + 3-NN | −0.148 (lower) | −0.422 (lower) |
| RF importance + 3-NN | −0.133 (lower) | −0.310 (lower) |
| MASA-PSO | −0.110 (lower) | −0.083 (lower) |
| EN-NSGA-II | −0.059 (lower) | −0.094 (lower) |

With a linear SVM or a random forest instead of 3-NN, SR-BPSO-ipk is significantly lower in all ten tests. The enrichment analysis of the plan was not carried out.

## Files

| Folder | Content |
|---|---|
| `logs_v3/` | one JSON file per dataset, method and run (7,140 files) |
| `logs_v3_pilot/` | pilot, runs 31–35: `v3/` holds the new versions, `v2ref/` the reference runs |
| `reclassified_v3/` | the logged panels scored with a linear SVM and a random forest; `registered_tests/` is the input of the Study 3a tests, the other folders are descriptive |
| `tables_v3/confirmatory/` | all pre-registered tests (`tests.csv`, `stats_v3_summary.md`) and the means per dataset |
| `tables_v3/rnaseq/` | means for the two RNA-sequencing cohorts, no test |
| `tables_v3/gap/`, `tables_v3/per_dataset/` | gap between inner and outer error; tests within each dataset |

## Reproducing the tests

```bash
python -m analysis.confirmatory --log-dir results/logs_v3 results/logs_v2 \
    --g1-json results/tables_v3/pilot_g1.json \
    --reclass-dir results/reclassified_v3/registered_tests \
    --sections g2 study2 study4 mutation descriptive study3a study3b study5 \
    --out-dir NEW_FOLDER
```
