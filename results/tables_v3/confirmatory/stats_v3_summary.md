# Campaign v3: pre-registered tests

Pilot decision: NO-GO. Reference method (REF): `srbpso_ipk`. Level 0.05, Holm within each family. Stability comparator for Lasso: `lasso_cv_knn`.

Gate G2 outcome: **F**

- BA higher than mRMR and Lasso: no
- stability higher than mRMR and Lasso: no
- BA non-inferior to all three: no
- panels smaller than all three: no
- stability higher than all three: no

- "Hard-cardinality repair matters": met
- "The mRMR repair operator matters": not met
- "The mutation does not help": met

## G2 BA

- G2 BA                  srbpso_ipk vs mrmr (bacc): mean difference -0.1403, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.00586: significantly lower
- G2 BA                  srbpso_ipk vs lasso_matched_knn (bacc): mean difference -0.0339, W+ 14, W- 41, zeros 0, p 0.19336, Holm p 0.19336: not significant
- G2 BA                  srbpso_ipk vs sahu2026 (bacc): mean difference -0.1246, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.00586: significantly lower

## G2 stability

- G2 stability           srbpso_ipk vs mrmr (stab): mean difference -0.4024, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.00586: significantly lower
- G2 stability           srbpso_ipk vs lasso_cv_knn (stab): mean difference -0.3700, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.00586: significantly lower
- G2 stability           srbpso_ipk vs sahu2026 (stab): mean difference -0.1984, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.00586: significantly lower

## G2 size

- G2 size                srbpso_ipk vs mrmr (size): mean difference -22.8127, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.00586: significantly lower
- G2 size                srbpso_ipk vs lasso_matched_knn (size): mean difference +1.7660, W+ 55, W- 0, zeros 0, p 0.00195, Holm p 0.00586: significantly higher
- G2 size                srbpso_ipk vs sahu2026 (size): mean difference -11.3947, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.00586: significantly lower

## G2 BA non-inferiority

- G2 BA non-inferiority  srbpso_ipk vs mrmr (bacc): mean difference -0.1403, W+ 0, W- 55, zeros 0, p 1.00000, Holm p 1.00000: non-inferiority not shown
- G2 BA non-inferiority  srbpso_ipk vs lasso_matched_knn (bacc): mean difference -0.0339, W+ 16, W- 39, zeros 0, p 0.88379, Holm p 1.00000: non-inferiority not shown
- G2 BA non-inferiority  srbpso_ipk vs sahu2026 (bacc): mean difference -0.1246, W+ 0, W- 55, zeros 0, p 1.00000, Holm p 1.00000: non-inferiority not shown

## Study 2

- Study 2                srbpso_ipk vs srbpso (bacc): mean difference -0.0943, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.01562: significantly lower
- Study 2                srbpso_ip vs srbpso (bacc): mean difference -0.0062, W+ 11, W- 44, zeros 0, p 0.10547, Holm p 0.42188: not significant
- Study 2                srbpso_ipx vs srbpso (bacc): mean difference -0.0200, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.01562: significantly lower
- Study 2                srbpso_ipx vs srbpso_ipx_ctl (bacc): mean difference +0.0067, W+ 44, W- 11, zeros 0, p 0.10547, Holm p 0.42188: not significant
- Study 2                srbpso_ipk vs srbpso (stab): mean difference -0.0090, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.01562: significantly lower
- Study 2                srbpso_ip vs srbpso (stab): mean difference -0.0006, W+ 20, W- 35, zeros 0, p 0.49219, Holm p 0.86328: not significant
- Study 2                srbpso_ipx vs srbpso (stab): mean difference -0.0080, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.01562: significantly lower
- Study 2                srbpso_ipx vs srbpso_ipx_ctl (stab): mean difference +0.0003, W+ 36, W- 19, zeros 0, p 0.43164, Holm p 0.86328: not significant

## Study 4 K=20

- Study 4 K=20           srbpso_ipk_K20u vs srbpso_ipk_K20u_V4 (bacc): mean difference +0.0208, W+ 47, W- 8, zeros 0, p 0.04883, Holm p 0.09766: not significant
- Study 4 K=20           srbpso_ipk_K20u vs srbpso_ipk_K20u_rt (bacc): mean difference +0.1067, W+ 55, W- 0, zeros 0, p 0.00195, Holm p 0.01172: significantly higher
- Study 4 K=20           srbpso_ipk_K20u vs srbpso_ipk_K20u_soft (bacc): mean difference -0.0581, W+ 5, W- 50, zeros 0, p 0.01953, Holm p 0.07812: not significant
- Study 4 K=20           srbpso_ipk_K20u vs srbpso_ipk_K20u_V4 (stab): mean difference -0.0042, W+ 20, W- 35, zeros 0, p 0.49219, Holm p 0.49219: not significant
- Study 4 K=20           srbpso_ipk_K20u vs srbpso_ipk_K20u_rt (stab): mean difference +0.2665, W+ 55, W- 0, zeros 0, p 0.00195, Holm p 0.01172: significantly higher
- Study 4 K=20           srbpso_ipk_K20u vs srbpso_ipk_K20u_soft (stab): mean difference +0.0696, W+ 49, W- 6, zeros 0, p 0.02734, Holm p 0.08203: not significant

## Study 4 K=10

- Study 4 K=10           srbpso_ipk_K10u vs srbpso_ipk_K10u_V4 (bacc): mean difference +0.0156, W+ 42, W- 13, zeros 0, p 0.16016, Holm p 0.32031: not significant
- Study 4 K=10           srbpso_ipk_K10u vs srbpso_ipk_K10u_rt (bacc): mean difference +0.0915, W+ 55, W- 0, zeros 0, p 0.00195, Holm p 0.01172: significantly higher
- Study 4 K=10           srbpso_ipk_K10u vs srbpso_ipk_K10u_soft (bacc): mean difference -0.1121, W+ 1, W- 54, zeros 0, p 0.00391, Holm p 0.01562: significantly lower
- Study 4 K=10           srbpso_ipk_K10u vs srbpso_ipk_K10u_V4 (stab): mean difference -0.0276, W+ 10, W- 45, zeros 0, p 0.08398, Holm p 0.25195: not significant
- Study 4 K=10           srbpso_ipk_K10u vs srbpso_ipk_K10u_rt (stab): mean difference +0.2307, W+ 55, W- 0, zeros 0, p 0.00195, Holm p 0.01172: significantly higher
- Study 4 K=10           srbpso_ipk_K10u vs srbpso_ipk_K10u_soft (stab): mean difference +0.0333, W+ 34, W- 21, zeros 0, p 0.55664, Holm p 0.55664: not significant

## Mutation

- Mutation               srbpso_ipk_K10u_V5 vs srbpso_ipk_K10u (bacc): mean difference +0.0003, W+ 55, W- 0, zeros 0, p 0.00098, Holm p 0.00391: non-inferior
- Mutation               srbpso_ipk_K20u_V5 vs srbpso_ipk_K20u (bacc): mean difference -0.0015, W+ 55, W- 0, zeros 0, p 0.00098, Holm p 0.00391: non-inferior
- Mutation               srbpso_ipk_K10u_V5 vs srbpso_ipk_K10u (stab): mean difference +0.0093, W+ 50, W- 5, zeros 0, p 0.00977, Holm p 0.01953: non-inferior
- Mutation               srbpso_ipk_K20u_V5 vs srbpso_ipk_K20u (stab): mean difference -0.0075, W+ 46, W- 9, zeros 0, p 0.03223, Holm p 0.03223: non-inferior

## Study 3a svm_linear

- Study 3a svm_linear    srbpso_ipk vs random_search (bacc_svm_linear): mean difference -0.0481, W+ 2, W- 53, zeros 0, p 0.00586, Holm p 0.00977: significantly lower
- Study 3a svm_linear    srbpso_ipk vs f500_bpso (bacc_svm_linear): mean difference -0.1483, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.00977: significantly lower
- Study 3a svm_linear    srbpso_ipk vs mrmr (bacc_svm_linear): mean difference -0.1144, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.00977: significantly lower
- Study 3a svm_linear    srbpso_ipk vs sahu2026 (bacc_svm_linear): mean difference -0.1012, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.00977: significantly lower
- Study 3a svm_linear    srbpso_ipk vs lasso_cv (bacc_svm_linear): mean difference -0.1386, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.00977: significantly lower

## Study 3a rf

- Study 3a rf            srbpso_ipk vs random_search (bacc_rf): mean difference -0.0426, W+ 1, W- 54, zeros 0, p 0.00391, Holm p 0.00977: significantly lower
- Study 3a rf            srbpso_ipk vs f500_bpso (bacc_rf): mean difference -0.1323, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.00977: significantly lower
- Study 3a rf            srbpso_ipk vs mrmr (bacc_rf): mean difference -0.1394, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.00977: significantly lower
- Study 3a rf            srbpso_ipk vs sahu2026 (bacc_rf): mean difference -0.1212, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.00977: significantly lower
- Study 3a rf            srbpso_ipk vs lasso_cv (bacc_rf): mean difference -0.1390, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.00977: significantly lower

## Study 3b

- Study 3b               srbpso_ipk vs svm_rfe (bacc): mean difference -0.1457, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.01172: significantly lower
- Study 3b               srbpso_ipk vs stability_selection (bacc): mean difference -0.1477, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.01172: significantly lower
- Study 3b               srbpso_ipk vs rf_importance (bacc): mean difference -0.1326, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.01172: significantly lower
- Study 3b               srbpso_ipk vs svm_rfe (stab): mean difference -0.2424, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.01172: significantly lower
- Study 3b               srbpso_ipk vs stability_selection (stab): mean difference -0.4216, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.01172: significantly lower
- Study 3b               srbpso_ipk vs rf_importance (stab): mean difference -0.3104, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.01172: significantly lower

## Study 5

- Study 5                srbpso_ipk vs masa_pso (bacc): mean difference -0.1095, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.00781: significantly lower
- Study 5                srbpso_ipk vs en_nsga2 (bacc): mean difference -0.0589, W+ 1, W- 54, zeros 0, p 0.00391, Holm p 0.00781: significantly lower
- Study 5                srbpso_ipk vs masa_pso (stab): mean difference -0.0832, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.00781: significantly lower
- Study 5                srbpso_ipk vs en_nsga2 (stab): mean difference -0.0943, W+ 0, W- 55, zeros 0, p 0.00195, Holm p 0.00781: significantly lower

## Sensitivity: G2 without colon and GLI_85 (does not change the outcome)

- G2 BA                  srbpso_ipk vs mrmr (bacc): mean difference -0.1430, W+ 0, W- 36, zeros 0, p 0.00781, Holm p 0.02344: significantly lower
- G2 BA                  srbpso_ipk vs lasso_matched_knn (bacc): mean difference -0.0331, W+ 10, W- 26, zeros 0, p 0.31250, Holm p 0.31250: not significant
- G2 BA                  srbpso_ipk vs sahu2026 (bacc): mean difference -0.1272, W+ 0, W- 36, zeros 0, p 0.00781, Holm p 0.02344: significantly lower
- G2 stability           srbpso_ipk vs mrmr (stab): mean difference -0.4217, W+ 0, W- 36, zeros 0, p 0.00781, Holm p 0.02344: significantly lower
- G2 stability           srbpso_ipk vs lasso_cv_knn (stab): mean difference -0.4046, W+ 0, W- 36, zeros 0, p 0.00781, Holm p 0.02344: significantly lower
- G2 stability           srbpso_ipk vs sahu2026 (stab): mean difference -0.2093, W+ 0, W- 36, zeros 0, p 0.00781, Holm p 0.02344: significantly lower
- G2 size                srbpso_ipk vs mrmr (size): mean difference -22.0108, W+ 0, W- 36, zeros 0, p 0.00781, Holm p 0.02344: significantly lower
- G2 size                srbpso_ipk vs lasso_matched_knn (size): mean difference +1.9875, W+ 36, W- 0, zeros 0, p 0.00781, Holm p 0.02344: significantly higher
- G2 size                srbpso_ipk vs sahu2026 (size): mean difference -10.5525, W+ 0, W- 36, zeros 0, p 0.00781, Holm p 0.02344: significantly lower
- G2 BA non-inferiority  srbpso_ipk vs mrmr (bacc): mean difference -0.1430, W+ 0, W- 36, zeros 0, p 1.00000, Holm p 1.00000: non-inferiority not shown
- G2 BA non-inferiority  srbpso_ipk vs lasso_matched_knn (bacc): mean difference -0.0331, W+ 12, W- 24, zeros 0, p 0.80859, Holm p 1.00000: non-inferiority not shown
- G2 BA non-inferiority  srbpso_ipk vs sahu2026 (bacc): mean difference -0.1272, W+ 0, W- 36, zeros 0, p 1.00000, Holm p 1.00000: non-inferiority not shown

A result that is not significant means "not shown", not "no difference".
