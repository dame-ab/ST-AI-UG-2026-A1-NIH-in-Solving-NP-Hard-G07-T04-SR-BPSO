# Campaign v2 results (Phase 2 revision)

Generated from `results/logs_v2/` (7 datasets × 18 methods × 30 runs = 3,780 runs, 0 failures) by `python -m analysis.stats --log-dir results/logs_v2 --out-dir results/tables_v2` and `python -m analysis.plots --log-dir results/logs_v2 --out-dir results/figures_v2 --png`. Every value is the mean over 30 runs of the per-run mean over 5 outer folds. Full tables: `results/tables_v2/`; figures: `results/figures_v2/`.

## Balanced accuracy (selected genes in brackets)

| Method | colon | ALLAML | GLIOMA | lung | Prostate_GE | GLI_85 | CLL_SUB_111 |
|---|--:|--:|--:|--:|--:|--:|--:|
| SR-BPSO (ours) | 0.752 (17) | 0.880 (8) | 0.708 (20) | 0.864 (28) | 0.870 (10) | 0.774 (18) | 0.704 (26) |
| Random Search | 0.699 (26) | 0.795 (27) | 0.707 (33) | 0.840 (42) | 0.822 (24) | 0.764 (37) | 0.640 (30) |
| BPSO | 0.736 (969) | 0.802 (3468) | 0.792 (2120) | 0.928 (1591) | 0.825 (2930) | 0.824 (10956) | 0.636 (5639) |
| BGWO | 0.750 (208) | 0.821 (877) | 0.771 (449) | 0.903 (332) | 0.833 (819) | 0.825 (3010) | 0.648 (2210) |
| F-500+BPSO | 0.816 (228) | 0.954 (195) | 0.726 (226) | 0.905 (226) | 0.900 (222) | 0.830 (212) | 0.701 (245) |
| Elastic Net | 0.824 (38) | 0.794 (43) | 0.511 (34) | 0.246 (14) | 0.929 (26) | 0.619 (26) | 0.526 (38) |
| mRMR + 3-NN | 0.825 (29) | 0.947 (23) | 0.715 (32) | 0.894 (38) | 0.924 (25) | 0.835 (31) | 0.819 (33) |
| mRMR-BLO (Sahu 2026) | 0.806 (20) | 0.927 (11) | 0.683 (19) | 0.877 (23) | 0.908 (17) | 0.823 (17) | 0.809 (24) |
| Lasso-CV | 0.802 (23) | 0.940 (25) | 0.607 (38) | 0.831 (44) | 0.918 (17) | 0.818 (24) | 0.836 (38) |
| Lasso-CV + 3-NN | 0.811 (23) | 0.929 (25) | 0.730 (38) | 0.915 (44) | 0.908 (17) | 0.789 (24) | 0.829 (38) |
| Lasso-matched | 0.817 (16) | 0.914 (7) | 0.561 (17) | 0.703 (26) | 0.925 (9) | 0.828 (17) | 0.816 (22) |
| Lasso-matched + 3-NN | 0.825 (16) | 0.902 (7) | 0.703 (17) | 0.876 (26) | 0.914 (9) | 0.798 (17) | 0.819 (22) |
| Elastic Net + 3-NN | 0.844 (38) | 0.957 (43) | 0.721 (34) | 0.490 (14) | 0.923 (26) | 0.770 (26) | 0.834 (38) |

## Stability of the selected genes across outer folds (Nogueira; = Kuncheva for equal sizes; 0 = chance, 1 = identical)

| Method | colon | ALLAML | GLIOMA | lung | Prostate_GE | GLI_85 | CLL_SUB_111 |
|---|--:|--:|--:|--:|--:|--:|--:|
| SR-BPSO | 0.034 | 0.026 | 0.006 | 0.021 | 0.041 | 0.003 | 0.004 |
| Random Search | 0.001 | 0.000 | 0.002 | 0.002 | 0.007 | -0.001 | 0.001 |
| BPSO | -0.000 | 0.001 | -0.000 | 0.002 | 0.002 | -0.000 | 0.000 |
| BGWO | 0.004 | 0.000 | 0.001 | 0.003 | 0.001 | 0.000 | 0.001 |
| F-500+BPSO | 0.246 | 0.259 | 0.276 | 0.351 | 0.302 | 0.259 | 0.371 |
| Elastic Net | 0.462 | 0.664 | 0.305 | 0.198 | 0.637 | 0.293 | 0.576 |
| mRMR + 3-NN | 0.443 | 0.455 | 0.250 | 0.522 | 0.476 | 0.227 | 0.361 |
| mRMR-BLO (Sahu 2026) | 0.216 | 0.135 | 0.115 | 0.256 | 0.234 | 0.112 | 0.199 |
| Lasso-CV | 0.259 | 0.349 | 0.242 | 0.584 | 0.320 | 0.222 | 0.385 |
| Lasso-CV + 3-NN | 0.259 | 0.349 | 0.242 | 0.584 | 0.320 | 0.222 | 0.385 |
| Elastic Net + 3-NN | 0.462 | 0.664 | 0.305 | 0.198 | 0.637 | 0.293 | 0.576 |

## Win/tie/loss of SR-BPSO on balanced accuracy (Wilcoxon signed-rank, Holm, p < 0.05; + = SR-BPSO significantly better)

| Versus | colon | ALLAML | GLIOMA | lung | Prostate_GE | GLI_85 | CLL_SUB_111 | W/T/L |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Random Search | + | + | = | = | + | = | + | 4/3/0 |
| BPSO | = | + | - | - | + | - | + | 3/1/3 |
| BGWO | = | + | - | - | + | - | + | 3/1/3 |
| F-500+BPSO | - | - | = | - | - | - | = | 0/2/5 |
| Elastic Net | - | + | + | + | - | + | + | 5/0/2 |
| mRMR + 3-NN | - | - | = | - | - | - | - | 0/1/6 |
| mRMR-BLO (Sahu 2026) | - | - | = | = | - | - | - | 0/2/5 |
| Lasso-CV | - | - | + | + | - | - | - | 2/0/5 |
| Lasso-CV + 3-NN | - | - | = | - | - | = | - | 0/2/5 |
| Lasso-matched | - | - | + | + | - | - | - | 2/0/5 |
| Lasso-matched + 3-NN | - | - | = | = | - | - | - | 0/2/5 |
| Elastic Net + 3-NN | - | - | = | + | - | = | - | 1/2/4 |

## Friedman + Nemenyi across the 7 datasets (balanced accuracy)

Friedman χ² = 25.15, p = 0.0141, k = 13 methods, N = 7 datasets; Nemenyi CD = 6.90 (α = 0.05). Average ranks (1 = best): mRMR + 3-NN 3.43; F-500+BPSO 5.00; Lasso-CV + 3-NN 5.14; Elastic Net + 3-NN 5.14; Lasso-matched 6.57; Lasso-matched + 3-NN 6.57; Lasso-CV 6.71; mRMR-BLO (Sahu 2026) 7.29; BGWO 7.43; BPSO 7.71; SR-BPSO 8.86; Elastic Net 10.00; Random Search 11.14. Diagram: `results/figures_v2/cd_bacc.svg`.

## Sparsity ablation (4 rows; balanced accuracy, genes, stability, F at α = 0.99; Holm p of BA vs SR-BPSO)

| Dataset | Unrepaired BPSO | Soft-penalty BPSO | Filter-first BPSO | Hard-repaired SR-BPSO |
|---|---|---|---|---|
| colon | 0.736 · 995 g · stab -0.00 · F 0.178, p=0.200 | 0.736 · 969 g · stab -0.00 · F 0.175, p=0.200 | 0.816 · 228 g · stab 0.25 · F 0.066, p<0.001 | 0.752 · 17 g · stab 0.03 · F 0.014 |
| ALLAML | 0.806 · 3555 g · stab 0.00 · F 0.138, p<0.001 | 0.802 · 3468 g · stab 0.00 · F 0.137, p<0.001 | 0.954 · 195 g · stab 0.26 · F 0.008, p<0.001 | 0.880 · 8 g · stab 0.03 · F 0.003 |
| GLIOMA | 0.795 · 2205 g · stab 0.00 · F 0.141, p<0.001 | 0.792 · 2120 g · stab -0.00 · F 0.138, p<0.001 | 0.726 · 226 g · stab 0.28 · F 0.048, p=0.107 | 0.708 · 20 g · stab 0.01 · F 0.032 |
| lung | 0.926 · 1653 g · stab 0.00 · F 0.049, p<0.001 | 0.928 · 1591 g · stab 0.00 · F 0.048, p<0.001 | 0.905 · 226 g · stab 0.35 · F 0.028, p<0.001 | 0.864 · 28 g · stab 0.02 · F 0.009 |
| Prostate_GE | 0.830 · 2979 g · stab 0.00 · F 0.120, p<0.001 | 0.825 · 2930 g · stab 0.00 · F 0.119, p<0.001 | 0.900 · 222 g · stab 0.30 · F 0.050, p<0.001 | 0.870 · 10 g · stab 0.04 · F 0.022 |
| GLI_85 | 0.817 · 11138 g · stab -0.00 · F 0.134, p<0.001 | 0.824 · 10956 g · stab -0.00 · F 0.133, p<0.001 | 0.830 · 212 g · stab 0.26 · F 0.043, p<0.001 | 0.774 · 18 g · stab 0.00 · F 0.017 |
| CLL_SUB_111 | 0.636 · 5664 g · stab -0.00 · F 0.286, p<0.001 | 0.636 · 5639 g · stab 0.00 · F 0.286, p<0.001 | 0.701 · 245 g · stab 0.37 · F 0.167, p=0.854 | 0.704 · 26 g · stab 0.00 · F 0.086 |

## Component ablation and hybrids (ΔF in percentage points vs full SR-BPSO; positive = worse; * Holm p < 0.05)

| Variant | colon | ALLAML | GLIOMA | lung | Prostate_GE | GLI_85 | CLL_SUB_111 |
|---|--:|--:|--:|--:|--:|--:|--:|
| H1: + GA uniform crossover | -0.40 | -0.14 | -0.41 | -0.28* | -0.22 | -0.52* | -2.26* |
| H2: + SSA leader chain | +0.50* | -0.04 | +0.77* | +0.08 | +0.16 | +0.14 | +0.65* |
| V1: w/o relevance seeding | +0.65* | +0.09 | +0.45 | +0.50* | +1.23* | +0.64* | +2.77* |
| V2: w/o time-varying transfer | +0.38 | +0.02 | +0.70* | +0.06 | +0.08 | +0.33* | +1.57* |
| V3: w/o sparsity repair | -0.03 | -0.00 | +0.01 | -0.04 | +0.00 | -0.01 | -0.05 |
| V4: w/o redundancy phase | -0.04 | +0.02 | +0.07 | -0.02 | +0.00 | +0.00 | -0.05 |
| V5: w/o stagnation mutation | +0.04 | -0.10 | -0.07 | +0.08 | -0.05 | -0.16 | +0.04 |
| V6: w/o relevance-biased flips | +0.88* | +0.08 | +1.39* | +0.40* | +0.71* | +0.72* | +1.96* |

## Balanced accuracy of the ablation variants and hybrids

| Variant | colon | ALLAML | GLIOMA | lung | Prostate_GE | GLI_85 | CLL_SUB_111 |
|---|--:|--:|--:|--:|--:|--:|--:|
| SR-BPSO | 0.752 | 0.880 | 0.708 | 0.864 | 0.870 | 0.774 | 0.704 |
| H1: + GA uniform crossover | 0.776 | 0.879 | 0.705 | 0.876 | 0.888 | 0.800* | 0.710 |
| H2: + SSA leader chain | 0.759 | 0.871 | 0.712 | 0.869 | 0.877 | 0.777 | 0.692 |
| V1: w/o relevance seeding | 0.738 | 0.826* | 0.679 | 0.847 | 0.828* | 0.762 | 0.667* |
| V2: w/o time-varying transfer | 0.758 | 0.875 | 0.719 | 0.878 | 0.878 | 0.781 | 0.692 |
| V3: w/o sparsity repair | 0.756 | 0.877 | 0.707 | 0.865 | 0.870 | 0.772 | 0.704 |
| V4: w/o redundancy phase | 0.752 | 0.880 | 0.704 | 0.857 | 0.870 | 0.774 | 0.704 |
| V5: w/o stagnation mutation | 0.759 | 0.868 | 0.708 | 0.869 | 0.871 | 0.774 | 0.705 |
| V6: w/o relevance-biased flips | 0.745 | 0.845* | 0.724 | 0.854 | 0.852 | 0.779 | 0.685 |
