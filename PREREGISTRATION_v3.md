# Pre-registration of campaign v3 (SR-BPSO gene selection)

**Status: in force from the commit that adds this file together with `analysis/g1_gate.py`.** Every rule that depends on data is binding from that commit. No new method may be run before it. The signature lines at the end record each author's agreement separately; a missing signature does not suspend a rule. **[C26]**

## Summary in plain language

**What this is.** We write down what we will run and how we will judge it before we see the new results, so that we cannot move the goalposts afterwards.

**Terms.**
- A *panel* is the set of genes a method selects.
- *Balanced accuracy (BA)* is the share of patients classified correctly, averaged so that every class counts equally.
- *Stability* says how much the panel stays the same when the training patients change (0 = chance, 1 = identical).
- The *inner error* is the error the search sees on its own training patients. The *gap* is the error on unseen patients minus the inner error; a large gap means overfitting.
- A *run* is one complete repetition with its own random split of the patients.
- *Significant* means p < 0.05 after a correction for making several comparisons.

**Why.** In campaign v2 our method, SR-BPSO, found small panels but overfitted. Its mean BA was below the simple mRMR filter on all 7 datasets, and its panels were far less stable.

**What changes.** The new version (v3-A) scores panels on three different inner splits instead of one, uses a smoother error, charges more for each gene, and returns the genes that many particles agree on instead of one "best" particle. A backup version (v3-B) also limits the search to 500 promising genes.

**What is compared.** Mainly v3 against mRMR, Lasso and a published 2026 swarm method. Five side studies always run: where the gene prior is computed, other classifiers and selectors, whether the repair step matters under a tight gene budget, recent methods plus RNA-seq data, and gene enrichment.

**Which data.** Ten microarray datasets (7 old, 3 new), 30 runs each, plus two RNA-seq cohorts (stomach and endometrial cancer) reported alongside.

**What counts as success.**
1. *Pilot*, on 2 datasets and 5 extra runs: v3 must cut the gap by at least 40% on both datasets and raise mean BA by at least 0.02 compared with v2.
2. *Final test*, across the 10 datasets: v3 must be significantly better than both mRMR and Lasso, on BA **and** on stability.

**What happens if it fails.** If the pilot fails, only the v3 runs are dropped. All side studies still run, and we report that the new version failed. If the final test fails, we report that too, and the paper becomes a benchmark study of overfitting. A null result is published, not hidden.

**What we admit.** We designed this knowing the v2 results. The pilot uses the same patients as the final test. With 10 datasets we can detect only differences that point the same way on nearly all of them.

---

## Conventions used in every section

- **v2** means `configs/default.json` at the tag `campaign-v2-final`. Code names in `code font` are method names in the run logs. **REF** is the SR-BPSO version that the paper reports: `srbpso_v3a` or `srbpso_v3b` after a GO, `srbpso_ipk` after a NO-GO (section 6).
- `q` is the run number, `f` = 1..K_out the outer fold, D_tr the outer training part of a fold, N the number of genes, |s| the number of genes in panel s, φ the relevance weight of a gene (ReliefF with 10 neighbours, scaled to [0.01, 1]).
- **[C1]–[C26]** mark details that had to be fixed to make a rule computable. They are listed again under "Drafting choices".
- The words "must", "iff" and "only" are binding.

## 1. Primary objective: v3-A (`srbpso_v3a`)

v3-A is v2 SR-BPSO with five changes. Everything not named here stays as in v2.

1. **Repeated inner cross-validation, R = 3.** For each D_tr, three stratified inner K_in-fold splits are drawn, with K_in = min(5, size of the smallest class in D_tr). Shuffle seeds: repeat 1 uses `q`, so it equals the v2 inner split; repeat r = 2, 3 uses `100000·(r−1) + 100·q + f`. **[C1]** The repeats are used only inside the search fitness. Selectors (mRMR, Lasso and so on) keep repeat 1 only.
2. **Balanced Brier loss.** For one inner fold with validation samples i, true classes y_i and 3-NN vote fractions p_ik (votes for class k divided by the number of neighbours, which is min(3, training size)):

   `B = mean over classes c present in the fold of [ mean over samples i with y_i = c of ½ · Σ_k (p_ik − 1[y_i = k])² ]`

   The factor ½ keeps B in [0, 1]. **[C2]** E(s) is the mean of B over all R·K_in folds. An empty panel has E = 1.
3. **Size term.** `F(s) = 0.9 · E(s) + 0.1 · |s| / K_max`, with K_max = 50 (or the arm's own K in section 8). F is minimised.
4. **Consensus panel.** After the last iteration, count for each gene how many of the 30 personal-best panels contain it. Keep the genes with a count of at least 15. If more than K_max remain, keep K_max of them, ordered by higher count, then higher φ, then smaller gene index. If none remains, return the global-best panel of the search. **[C3]** The number of folds that used this fallback is reported.
5. **Prior scope `inner_folds`.** φ is the mean over the K_in folds of repeat 1 of φ^(j), the prior computed on the training part of inner fold j only. This reduces, but does not remove, the influence of inner-validation patients on the prior, and the paper must say so.

The logged F and E describe the returned panel. They are computed once after the search and do not count towards the evaluation budget.

**Extra logged value `inner_bal_error`:** the balanced 3-NN error (1 − mean per-class recall per fold, averaged over folds) of the final panel on repeat 1 of the inner split. For v2 `srbpso` this equals the logged `inner_cv_error`.

## 2. Fallback objective: v3-B (`srbpso_v3b`)

v3-B is v3-A with the search limited to a pool of M = 500 genes: the 500 genes with the highest φ of section 1 item 5, ties by smaller gene index. **[C4]** Genes outside the pool can never be selected by seeding, flips, repair or mutation. φ keeps its values and is not rescaled; seeding probabilities are normalised over the pool.

Both versions run in the same pilot. **Selection rule:** if v3-A passes the pilot gate, v3-A is used, whatever v3-B does. If only v3-B passes, v3-B is used. If neither passes, the result is NO-GO. No third version may be added.

## 3. Study 2: where the gene prior is computed

Four arms, all with the v2 objective, compared with v2 `srbpso` on the same outer splits. They run whatever the pilot shows.

| Arm | Prior | Inner cross-validation |
|---|---|---|
| `srbpso_ipk` | one sub-swarm per inner fold j; its prior φ^(j) comes from the training part of fold j only | sub-swarm j is scored only on fold j |
| `srbpso_ip` | one swarm; mean of the φ^(j) | v2 inner split |
| `srbpso_ipx` | ReliefF on a stratified 20% hold-out of D_tr | drawn on the other 80% only |
| `srbpso_ipx_ctl` | ReliefF on a stratified subsample **of that 80%**, as large as the hold-out | the same 80% as `srbpso_ipx` |

`srbpso_ipx` minus `srbpso_ipx_ctl` isolates the effect of the prior seeing validation patients. `srbpso_ipx_ctl` minus `srbpso` shows the effect of losing data.

**Exact rules for `srbpso_ipk`. [C5]**
- The 30 particles are split as evenly as possible over the K_in sub-swarms; the first (30 mod K_in) sub-swarms get one extra particle.
- Sub-swarms run one after another in fold order, from one random generator seeded `100·q + f`. T = 100 and the stagnation limit of 10 apply to each sub-swarm.
- The z-scoring and the repair correlations of sub-swarm j use the training part of fold j only.
- Final panel: genes in at least ⌈K_in/2⌉ of the K_in sub-swarm global bests. If more than K_max remain, order by higher count, then higher mean φ^(j), then smaller index. If none remains, take the sub-swarm global best with the lowest inner error on its own fold; ties go to the smaller panel, then to the lower fold number. The number of folds that used this fallback is reported.
- Budget: at most 30 + 3,000 + 10·K_in evaluations (3,080 for K_in = 5, 3,070 for K_in = 4), against 3,040 for v2. Each evaluation scores one inner fold instead of K_in, so this arm uses far fewer classifier fits than v2. The paper states both numbers.

**Exact rules for the hold-out arms. [C6]** The hold-out is the test part of scikit-learn's `train_test_split(test_size=0.2, stratify=y_tr, random_state=100·q+f)` on D_tr. The control subsample is the training part of `train_test_split(train_size=<hold-out size>, stratify=<labels of the 80%>, random_state=100·q+f)` on the 80%. Inner folds are drawn on the 80% with seed q; their number is min(5, size of the smallest class in the 80%), which is 3 to 5 on the ten microarray datasets. ReliefF skips a class that is absent from its subsample and uses all available neighbours when a class has fewer than 10. Repair correlations use all of D_tr (they use no labels), and the final 3-NN is trained on all of D_tr. For these two arms `inner_bal_error` is computed on their own inner folds and labelled as such.

**Prior scope of the reported method:** `srbpso_ipk` after a NO-GO; the `inner_folds` scope for v3-A and v3-B after a GO.

## 4. Hyperparameters

One configuration for all datasets. Nothing is tuned per dataset or on outer-test results.

**Global keys of `configs/v3.json`.** They equal v2, except for `campaign: "v3"`, `log_subdir: "logs_v3"`, `table_subdir: "tables_v3"`, `figure_subdir: "figures_v3"`, `datasets` (section 5) and `_comment`.

| Group | Values |
|---|---|
| `swarm` | P = 30, T = 100, w_max = 0.9, w_min = 0.4, c1 = c2 = 2.0, v_max = 4.0, v_end = 1.0 |
| `fitness` | alpha = 0.99, knn_k = 3, balanced_error = true |
| `srbpso` | k0 = 20, K_max = 50, tau = 0.8, Delta = 10, m_mut = 5, eps_phi = 0.01, prior = relieff, relieff_k = 10, flip_bias = 0.5, repair = mrmr, repair_guard = 4, ga_frac = 0.2 |
| `cv` | K_out_max = 5, K_in_max = 5 |
| `lasso` | n_lambdas = 50, lambda_ratio = 0.001, max_iter = 2000, tol = 0.0001, select = capped_bacc |
| `elastic_net` | l1_ratio = 0.5, n_lambdas = 30, lambda_ratio = 0.01, max_iter = 1000, tol = 0.001, stop_factor = 2 |
| `baselines` | filter_top = 500 |
| `sahu2026` | n_lions = 30, n_prides = 4, nomad_frac = 0.2, sex_rate = 0.8, roam_frac = 0.2, mating_prob = 0.3, mutation_prob = 0.2, immigrate_rate = 0.4, hunt_prob = 0.5, mate_male_prob = 0.5, bound = 4.0 |
| `runs` | 30 |

**Per-method overrides.** They apply only to the methods named, and the merged settings are logged in every run as `effective_config`.

| Methods | Overrides |
|---|---|
| `srbpso_v3a`, `srbpso_v3b`, `random_search_v3`, `f500_bpso_v3`, `sahu2026_v3` | `fitness.alpha` = 0.9, `fitness.loss` = brier, `fitness.size_norm` = K_max, `cv.K_in_repeats` = 3 |
| `srbpso_v3a`, `srbpso_v3b` | also `srbpso.final` = consensus, `srbpso.prior_scope` = inner_folds |
| `srbpso_v3b` | also `srbpso.search_pool` = {by: relieff_inner, M: 500} |
| `srbpso_ipk`, `srbpso_ip`, `srbpso_ipx`, `srbpso_ipx_ctl` | `srbpso.prior_scope` = per_fold_swarms, inner_folds, holdout, holdout_ctl; `srbpso.prior_holdout_frac` = 0.2 for the last two |
| Study 4 arms | section 8 |

The settings of the new selectors (section 9) and of the two recent methods (section 10) are stored with those methods in the same way, not as global keys.

**Seeds.** Outer split and inner split repeat 1: `q`. Every search, selector and classifier that needs randomness: `100·q + f`.

## 5. Datasets and runs

**Microarray, n = 10.** Files are used as distributed by the scikit-feature repository, `https://jundongl.github.io/scikit-feature/files/datasets/<name>.mat`. Genes are z-scored inside the experiment on training data only. The loader refuses a file whose SHA-256 differs from the table.

| Dataset | Samples | Genes | Classes | Smallest class | SHA-256 |
|---|--:|--:|--:|--:|---|
| colon | 62 | 2,000 | 2 | 22 | `ffcdeba03eb67cec403fa1dc9f827c22a6e2c57786bf3e01dfe1b4b3e25e0a2f` |
| ALLAML | 72 | 7,129 | 2 | 25 | `068afe0fe1021932e1e7d801294c267de8aeaa9d41899acfac024e72b0d44c1e` |
| GLIOMA | 50 | 4,434 | 4 | 7 | `c31cd32edd770c7a102729839e670e588bc959a591e0eae5a0676c9ca11d4c4f` |
| lung | 203 | 3,312 | 5 | 6 | `ecd10b5edd8bd5c710ffb4c0c90c832d6279124331c16b8e71e82ba6f0db4f79` |
| Prostate_GE | 102 | 5,966 | 2 | 50 | `050b598534dbc662f23e30f39b41354b61d02ab8567837bcf9b1091c1c636ab4` |
| GLI_85 | 85 | 22,283 | 2 | 26 | `c1170b0b7ef8dc8e5d4982deb179da81035c766a5c2b74aff55270d65007b57a` |
| CLL_SUB_111 | 111 | 11,340 | 3 | 11 | `2084fd7418479f70d8c3d9b46bd7e8525c6c1e46b78be7222e389b0c8cf9643f` |
| TOX_171 | 171 | 5,748 | 4 | 39 | `f52f57e61775b7830c84750456d7fadfd220d1cc8eed26419c3390eb9216cc84` |
| SMK_CAN_187 | 187 | 19,993 | 2 | 90 | `96ff62a9dad001b4bb28a5c31f69e9c41fb1f42d02e4b39c31e4a57b46238aa7` |
| Carcinom | 173 (174 in the file) | 9,182 | 11 | 6 | `d4858d40e0f49254fc92a5471eb90114da45742ed7108f6ba4feb468c9ab9c3a` |

Class sizes in label order: TOX_171 45/45/39/42; SMK_CAN_187 90/97; Carcinom 25/8/26/23/12/11/7/27/6/14/14 after the removal below. The three files were downloaded on 2026-12-28; all values are finite and no gene is constant.

**Duplicate sample in Carcinom. [C19]** Rows 113 and 160 of the file (counting from 1) are identical in all 9,182 genes and have the same label. Row 160 is removed before any split, so that a copy of a training sample can never be a test sample. No other dataset of the table contains two identical rows.

*Excluded:* lymphoma and nci9, because their smallest class has 2 samples and the inner split cannot be built. leukemia is excluded as a likely duplicate of ALLAML, and lung_discrete as low-dimensional. No dataset may be added or removed after the commit. If a file cannot be used for a technical reason, this is logged as a deviation before any v3 test number exists, and all tests use the remaining n.

**RNA-seq. [C20]** Two TCGA cohorts, reported alongside. They are never part of the across-dataset tests of sections 6–10. The task is the molecular subtype of the primary tumour. These subtypes are defined from virus status, mutations, microsatellite instability and DNA copy number, not from gene expression, so the labels are not derived from the features. (This is why breast-cancer PAM50 subtypes, which are defined from the expression of 50 genes, are not used.)

| Cohort | Patients | Genes in the matrix | Classes (patients) | SHA-256 of the expression file |
|---|--:|--:|---|---|
| `TCGA_STAD`, stomach | 373 | 19,944 | CIN 222, EBV 30, GS 49, MSI 72 | `0dad0cc6dc8681fc473a5de1abb62998fcc7d9db80e295c9d4e77fef98e4ebd5` |
| `TCGA_UCEC`, endometrium | 507 | 19,944 | CN_HIGH 160, CN_LOW 144, MSI 124, POLE 79 | `4ed49194b637309a71efcc37baa4089dd4ceb13f16a718fcd9bd45ae6574be0e` |

- *Expression:* UCSC Xena GDC hub, `https://gdc.xenahubs.net/download/TCGA-STAD.star_counts.tsv.gz` and `.../TCGA-UCEC.star_counts.tsv.gz`: STAR gene counts of GDC Data Release 40, stored as log2(count + 1), 60,660 genes, Xena versions 05-09-2024 and 05-10-2024.
- *Labels*, matched by the first 15 characters of the barcode: column `Subtype_Selected` of `https://pancanatlas.xenahubs.net/download/TCGASubtype.20170308.tsv.gz`, SHA-256 `fa8f77e8b1075805befb6b39c0196b66c588c97fcb057d8ab1a2e321c6041975`. STAD classes: `GI.CIN`, `GI.EBV`, `GI.GS`, and `GI.HM-indel` (called MSI here). UCEC classes: `UCEC.CN_HIGH`, `UCEC.CN_LOW`, `UCEC.MSI`, `UCEC.POLE`. Excluded: samples without a label, `UCEC.NA`, and the 7 stomach tumours of class `GI.HM-SNV`, too few for nested cross-validation.
- *One sample per patient:* only primary tumours (sample type 01). The patient is the first 12 characters of the barcode. If a patient has several primary samples, the first barcode in alphabetical order is kept (4 patients in UCEC, none in STAD). Patients are sorted by barcode. So no patient can be in two folds. SHA-256 of the resulting list, one line `barcode<TAB>class` per patient: STAD `d481b22c04b6c246c002be6520788a060fff85a51a69877f0fd5b68a12358a62`, UCEC `a9e25f81f780fa7a0d78eff0ead1f3a5d2e5dc240960f7c26b91642cfeb18dbb`.
- *Normalisation:* counts are recovered as 2^x − 1, divided by the sum of all 60,660 genes of the same sample, multiplied by 10⁶ (CPM), and transformed to log2(CPM + 1). Each sample uses only its own values, so nothing passes between folds.
- *Genes:* protein-coding genes of GENCODE release 36 (`gencode.v36.annotation.gtf.gz`, SHA-256 `81359865bab048361cbeaf91c9441aac4c700b63978e6691d579d78bf2322d30`), without the 18 `_PAR_Y` copies, in the row order of the expression file. This list does not depend on the patients.
- *Low-expression filter, without labels:* in each outer fold, a gene stays only if CPM ≥ 1 in at least 10% of the samples of D_tr. The outer test fold is not looked at. All methods receive the same filtered matrix. About 15,500 genes remain per fold. Selected genes are logged with their index among the 19,944 genes, and N = 19,944 in the stability estimator.

**Splits.** K_out = min(5, smallest class) stratified outer folds. This gives K_out = 5 on all ten microarray datasets and both cohorts. The inner split has 5 folds, except in those folds of lung and Carcinom where a class keeps only 4 training samples; there K_in = 4 by the rule of section 1. This was checked for runs 1–30.

**Methods that do not run on the new data. [C21]** BPSO, BGWO, Unrepaired BPSO and Elastic Net are not run on TOX_171, SMK_CAN_187, Carcinom or the TCGA cohorts, because of their cost. Their v2 results on the 7 old datasets stay in the tables. Consequences: these methods (Elastic Net with both of its rows) are in no across-dataset test on 10 datasets; the 10-dataset Friedman table has 9 rows instead of 13; Study 3a has 5 tests per classifier instead of 8. No across-dataset statement about these methods goes beyond the 7 old datasets.

**Laptops.** Four laptops are used: Intel Core i5-1135G7 (4 cores, 8 threads, 15 GiB, Ubuntu); Intel Core i3-1115G4 (2 cores, 4 threads, 7.4 GiB, Ubuntu); Intel Core i5-12500H (12 cores, 16 threads); and a 12-thread Windows 11 laptop whose CPU model is not yet confirmed. Which laptop runs which dataset is an operational choice. It may be fixed or changed later, because no decision rule depends on it: seeds fix the splits and the searches, run times are never a criterion, and they are compared only within one machine. The pilot runs of one dataset are all made on one laptop, so that the CPU-time ratio of the gate script is meaningful. Every log records its environment.

**Runs.** Pilot: runs 31–35 on colon and GLI_85. Confirmatory: runs 1–30 on every dataset. Pilot runs never enter a confirmatory test or table. Run 99 is for smoke tests and timing and is never analysed.

## 6. Decision gates

**Definitions.**
- *Fold BA* is the mean per-class recall of the 3-NN on the outer test fold, over the classes present in it. *Run BA* is the mean over the outer folds. *Dataset BA* is the mean over the runs.
- *Gap* = (1 − fold BA) − `inner_bal_error`, averaged over folds, then over runs.
- *Stability* is the Nogueira estimator over the K_out panels of one run, averaged over runs.
- For v2 `srbpso`, `inner_bal_error` is the logged `inner_cv_error` (section 1).

### Gate G1 (pilot)

Data: `srbpso_v3a`, `srbpso_v3b` and v2 `srbpso` on colon and GLI_85, runs 31–35. A version passes iff both hold:

1. on **each** of the two datasets, v2 gap > 0 and gap(version) ≤ 0.60 · gap(v2) **[C7]**;
2. the mean over the two datasets of [dataset BA(version) − dataset BA(v2)] is ≥ 0.02.

Values are compared after rounding to 10 decimals. The selection rule of section 2 then gives GO-A, GO-B or NO-GO. CPU time is reported and is not a criterion.

The printed result of the script in section 11 **is** the decision; the authors record it and cannot overrule it. **[C8]** The pilot counts only if all 5 runs of all three methods exist on both datasets. It may be repeated only if a technical check fails that does not look at the gap or BA of SR-BPSO (wrong commit, wrong configuration, or mRMR results that differ between the two configurations). The reason is logged and the first logs are kept.

**What NO-GO changes.** Only `srbpso_v3a`, `srbpso_v3b`, `random_search_v3`, `f500_bpso_v3` and `sahu2026_v3` are dropped. Studies 2 to 6 and the new datasets run in full. The reported method becomes `srbpso_ipk`, always shown next to v2 `srbpso`. The final outcome is F.

### Gate G2 (confirmatory)

Data: runs 1–30 on the 10 microarray datasets. REF is compared with three methods.

| Comparator | BA from | Stability from | Panel size from |
|---|---|---|---|
| mRMR | `mrmr` | `mrmr` | `mrmr` |
| Lasso | `lasso_matched_knn` | `lasso_cv_knn` | `lasso_matched_knn` |
| Published swarm method | `sahu2026_v3` | `sahu2026_v3` | `sahu2026_v3` |

After a NO-GO the same tests are still computed and reported, with REF = `srbpso_ipk` and `sahu2026` in place of `sahu2026_v3`, but the outcome stays F whatever they show. `lasso_matched_knn` is the Lasso panel whose size is closest to, and not above, the REF panel size in the same run and fold, classified with 3-NN. Its genes are not logged, so stability uses `lasso_cv_knn`. This choice is final.

BA, stability and size are three separate families of 3 two-sided tests each, and non-inferiority is a fourth family of 3 one-sided tests. Each family is Holm-corrected on its own (test in section 7). **[C9]** The outcomes are checked in this order; the first that holds is the outcome.

- **P (pass):** REF is significantly higher than mRMR **and** than Lasso, on BA **and** on stability. All four are required.
- **Q (partial):** REF is non-inferior in BA to **all three** comparators at a margin of 0.02, **and** REF has either significantly smaller panels than all three or significantly higher stability than all three. **[C10]** The size route cannot succeed, because `lasso_matched_knn` is never larger than REF by construction. In practice Q needs higher stability against all three.
- **F (fail):** anything else, including NO-GO and any required test that cannot be computed.

Only P counts as success. Q is reported as a descriptive finding, with the same consequences as F.

**Consequences for the text.** The paper is framed as a benchmark and stability study under every outcome.
- The method is called "stable" only under P.
- Under Q or F the main message is that the revised objective did not reach its goal, together with the analysis of overfitting in swarm-based gene selection.
- The wording about the repair step follows the two claims of section 8.

## 7. Statistics

**Level.** α = 0.05 throughout. Significant means Holm-adjusted p < 0.05, strictly.

**Main test, across datasets.** The exact Wilcoxon signed-rank test on one paired difference per dataset (dataset means over runs 1–30). **[C11]**
1. d = value(first method) − value(second method), rounded to 10 decimals.
2. Zero differences are dropped, and the number dropped is reported. If all are zero, p = 1.
3. |d| is ranked; ties get the average rank. W⁺ and W⁻ are the rank sums of the positive and negative differences.
4. The p-value comes from all 2^m equally likely sign assignments of the m remaining ranks. Two-sided: p = min(1, 2·P(W ≤ min(W⁺, W⁻))). No normal approximation is used.
5. Direction: "higher" iff W⁺ > W⁻, "lower" iff W⁺ < W⁻.

**Non-inferiority.** The same test, one-sided, on d + margin, with d = REF − comparator (rounding after adding the margin): p = P(W⁺ ≥ observed W⁺). The method is non-inferior iff the Holm-adjusted p < 0.05.

**Holm correction.** Sort the m p-values of the family, multiply the k-th smallest by (m − k + 1), take the running maximum and cap at 1.

**Families.** Each is corrected on its own. No other across-dataset test may be called confirmatory.

| Family | Tests | Count |
|---|---|--:|
| G2 | BA, stability, size, BA non-inferiority: REF vs the three comparators | 4 × 3 |
| Study 2 | {`srbpso_ipk`, `srbpso_ip`, `srbpso_ipx`} vs `srbpso`, and `srbpso_ipx` vs `srbpso_ipx_ctl`, each on BA and stability **[C12]** | 8 |
| Study 3a, one family per classifier | REF vs each of five baseline panels, on BA (section 9) | 5 |
| Study 3b | REF vs three selectors, on 3-NN BA and stability | 6 |
| Study 4, K = 20 (primary) | full repair vs three alternatives, on BA and stability (section 8) | 6 |
| Study 4, K = 10 (secondary) | the same tests | 6 |
| Mutation | non-inferiority of the arm without mutation (section 8) | 4 |
| Study 5 | REF vs two methods, on BA and stability (section 10) | 4 |

**What the design can and cannot reach.** The smallest possible two-sided p is 2/2^n: 0.0156 for n = 7, 0.0078 for n = 8, 0.00195 for n = 10, and 0.25 for n = 3. For n = 10 without ties or zeros:

| Holm step | p must be below | Largest allowed rank sum of the datasets that disagree |
|---|--:|--:|
| first of 8 | 0.00625 | 2 (p = 0.0059) |
| first of 6 | 0.00833 | 2 (p = 0.0059) |
| first of 5 | 0.01 | 3 (p = 0.0098) |
| first of 4 | 0.0125 | 3 (p = 0.0098) |
| first of 3 | 0.0167 | 4 (p = 0.0137) |
| last (one test) | 0.05 | 8 (p = 0.0488) |

So every family can reach significance, but only if nearly all datasets agree and the exceptions are among the smallest differences. A real advantage that holds on, say, 7 of 10 datasets will usually **not** be significant. No formal power calculation was made. A non-significant result means "not shown", not "no difference". **A null result will be reported with the same prominence as a positive one.**

**Kept from v2, descriptive.** These tables use a fixed set of 13 rows: SR-BPSO, Random Search, BPSO, BGWO, F-500+BPSO, Elastic Net, Elastic Net + 3-NN, mRMR + 3-NN, mRMR-BLO, Lasso-CV, Lasso-CV + 3-NN, Lasso-matched, Lasso-matched + 3-NN. REF takes the SR-BPSO row, and the baselines keep their v2 objective.
- Per dataset: two-sided Wilcoxon signed-rank on the 30 paired runs, Holm over the other rows present on that dataset, win/tie/loss counts, computed with the existing functions in `analysis/stats.py`. These 30 runs reuse the same patients, so they are not evidence of generalisation.
- Across datasets: Friedman test and Nemenyi critical difference on dataset BA, once on the 7 old datasets with all 13 rows, and once on all 10 with the 9 rows that are run on all 10: SR-BPSO, Random Search, F-500+BPSO, mRMR + 3-NN, mRMR-BLO, Lasso-CV, Lasso-CV + 3-NN, Lasso-matched, Lasso-matched + 3-NN. On the new datasets the per-dataset tables have these 9 rows, so Holm covers 8 comparisons there and 12 on the old datasets.
- New arms never enter the 13 rows; they are registered in the separate group `exp`.

**Added, descriptive, never used for a decision.**
- Friedman ranks with Holm against REF: z = (R_i − R_REF) / √(k(k+1)/(6n)), two-sided, on the same two sets of rows.
- Nadeau–Bengio corrected t-test per dataset on the J = 30·K_out paired fold differences: t = mean / √((1/J + ρ)·s²), ρ = mean of n_test/n_train, s² with divisor J − 1, J − 1 degrees of freedom, two-sided.
- Cliff's δ on the 30 run values, with a 95% percentile bootstrap interval (10,000 resamples of runs, seed 0). **[C13]**

**Sensitivity.** G2 is repeated without colon and GLI_85 (n = 8). Means are reported for the three new datasets alone, without a test, because n = 3 cannot reach significance. Neither changes the outcome.

**Missing data.**
- A failed run is rerun with the same seed. Nothing is imputed.
- If a method still lacks any of its 30 runs on a dataset, or any run value is undefined there (for example, stability of an empty panel), its tests that need this dataset are not computed. They count as "not significant" and "not non-inferior", and are shown as n/a. They still count in the family size m, with p = 1.
- A method that by plan does not run on all 10 datasets is in no across-dataset family and is reported descriptively. **[C14]**

**Never done.** No significance test on the training fitness F in v3 results. No comparison of F between different objectives. No change of metric, test, family or comparator after the commit.

## 8. Fairness, Study 4 (tight gene budget) and the repair claims

**Fairness.**
- After a GO, `random_search_v3`, `f500_bpso_v3` and `sahu2026_v3` are run with the v3 fitness (section 1, items 1–3). They return their usual best panel, not a consensus. Their gene filters stay computed on D_tr exactly as in v2, because one search needs one filtered pool. The paper states that this keeps some influence of inner-validation patients on the filter. **[C15]**
- Methods without the suffix `_v3` keep the v2 objective. BPSO, BGWO and Unrepaired BPSO are labelled "uncapped references, v2 objective".
- mRMR, Lasso and Elastic Net do not use F, so their v2 logs are reused on the 7 old datasets; the splits are identical.
- Run times are compared only between runs made on the same machine.
- mRMR + 3-NN, mRMR-BLO, Lasso-matched + 3-NN, Lasso-CV + 3-NN, Elastic Net + 3-NN and F-500+BPSO stay in every main results table, for every dataset on which they are run.

**Study 4 arms.** Base B is REF. All arms start from masks in which every gene of the search space is on with probability 0.5; relevance seeding is off. Relevance-biased flips stay on. K_max is replaced by K ∈ {10, 20} everywhere, including the size term of F and the consensus cap. Data: the 10 microarray datasets, runs 1–30.

| Arm | Suffix | Difference from B |
|---|---|---|
| (a) full repair | `_K{K}u` | none; mRMR repair |
| (b) relevance only | `_K{K}u_V4` | repair keeps the K genes with the highest φ, without the redundancy term |
| (c) random truncation | `_K{K}u_rt` | if \|s\| > K, keep K of the selected genes, drawn uniformly without replacement from the search's random generator |
| (d) soft penalty | `_K{K}u_soft` | no repair except for empty masks; F gets the extra term β · max(0, \|s\| − K)/K with **β = 1.0** |
| (e) no mutation | `_K{K}u_V5` | (a) without the stagnation mutation |

In arm (d) the final panel is never cut to K, not even by the consensus rule. The share of folds with a panel above K is reported. **[C16]**

**Two repair claims,** decided at K = 20 only, across datasets, two-sided, Holm over the 6 tests {(a) vs (b), (a) vs (c), (a) vs (d)} × {BA, stability}:

- **"Hard-cardinality repair matters"** holds iff (a) is significantly higher than (c) on BA or on stability, and not significantly lower than (c) on the other. The paper's title may name the repair only if this holds.
- **"The mRMR repair operator matters"** holds iff the first claim holds **and** (a) is significantly higher than (b) on BA or on stability, and not significantly lower than (b) on the other. It may be listed as a contribution only if this holds.

The comparison with (d) is reported and does not decide a claim. The K = 10 results are reported and cannot rescue a claim. "Not significantly lower" is weak evidence, so the paper reports the size of the difference. The full repair first keeps the 4·K genes with the highest φ, so a win over random truncation may come from relevance ranking alone; the paper says so next to the first claim.

**Mutation rule.** "The mutation does not help" holds iff (e) is non-inferior to (a) in all four tests {BA, stability} × {K = 10, 20}, each with margin 0.02, Holm over the 4 tests. If so, the mutation is described as optional and not as a contribution. If not, the paper reports the four differences without that claim. The method is not changed afterwards. The stability margin is large compared with the v2 stability of SR-BPSO (0.003 to 0.041), so the stability half of this rule is easy to pass; the paper says so.

## 9. Study 3: other classifiers and selectors

**3a, classifiers.** Every logged panel is reclassified without a new search. Genes are z-scored on D_tr, the classifier is trained on D_tr and tested once on the outer test fold.
- Linear SVM: scikit-learn `SVC(kernel="linear", C=1)`, other settings default.
- Random forest: `RandomForestClassifier(n_estimators=500, random_state=100·q+f)`, other settings default. **[C17]**

Tests, separately for SVM and RF: REF vs the panels of Random Search, F-500+BPSO, mRMR, mRMR-BLO (`sahu2026`) and Lasso-CV, on BA: 5 tests. The panels of BPSO, BGWO and Elastic Net are reclassified on the 7 old datasets and reported without a test. Lasso-matched panels are not logged and cannot be reclassified.

**3b, selectors.** SVM-RFE, stability selection and random-forest importance; 30 runs on all datasets, including the RNA-seq cohorts. Each gives a gene ranking. The panel size is chosen from {5, 10, …, 50} by the mean inner-fold BA of the 3-NN on repeat 1 of the inner split, ties to the smaller size, with the ranking recomputed on each inner training part. The final ranking uses D_tr. The panels are judged with the 3-NN in the 6 tests of Study 3b, and also reported with SVM and RF.

**Settings of the three selectors. [C22]** Each ranking uses only the training part it is given. Genes are z-scored on that part for the first two; the random forest uses the values as they are. Software: scikit-learn 1.9.1. Settings not named are the library defaults. Remaining ties go to the smaller gene index.
- *SVM-RFE* (Guyon et al. 2002): `SVC(kernel="linear", C=1)`. The score of a gene is the sum of its squared weights over all rows of `coef_` (one row per pair of classes). While more than 50 genes remain, the 10% with the lowest scores are removed (rounded down, at least one, never going below 50); from 50 on, one gene at a time. The ranking is the reverse order of removal.
- *Stability selection* (after Meinshausen and Bühlmann 2010): 100 subsamples without replacement, each a stratified half of the training part (`StratifiedShuffleSplit(n_splits=100, train_size=0.5, random_state=100·q+f)`). Base model: L1 logistic regression, `LogisticRegression(l1_ratio=1, solver="liblinear", C=10·c_min, random_state=100·q+f)`, one model for two classes and one model per class against the rest otherwise, where c_min = `l1_min_c(loss="log")` is the smallest C with a non-zero weight for that model. A class that is absent from a subsample is skipped there. A gene counts as selected in a subsample if any model gives it a non-zero weight. Rank: selection frequency, then mean absolute weight. No frequency threshold is used, because the panel size is chosen as above.
- *Random-forest importance:* `RandomForestClassifier(n_estimators=500, random_state=100·q+f)`, mean decrease in Gini impurity (`feature_importances_`), no recursive elimination.

## 10. Study 5 (recent methods and RNA-seq) and Study 6 (enrichment)

**Methods.** `masa_pso` (MASA-PSO) and `en_nsga2` (Elastic Net–guided NSGA-II, the named substitute for DRP-NSGA-II). Both use the outer splits of v2, see only D_tr, return at most 50 genes, use at most 3,040 fitness evaluations per outer fold, use seed `100·q + f`, and are judged with the final 3-NN. 30 runs on all ten datasets and both cohorts. Tests: section 7.

**MASA-PSO. [C23]** Deng, Zhao and Han, IJCAI 2026, pp. 6689–6697, doi 10.24963/ijcai.2026/744. Code: `https://github.com/HDD7/MASA-PSO`, commit `8403ffab6bbb8d83880939b4944742c9eeeeb2f3` (2025-09-17), MIT licence, file `PSO.py` (SHA-256 `5f5e0dc5574bcf3a89c5b57d0ddd7b352a19298776d4d5960a69d98fbc4fa987`). The paper itself links an anonymous copy of its code; we matched the repository by title and method.
- *How it is run.* The released file is a script: it relies on global variables, reads one fixed dataset, scales all samples together before splitting, and passes the test fold into the search in order to print test accuracy. We therefore port its search to our runner, keeping the licence notice. The port must give the same best panel and fitness as the released classes on a synthetic dataset with the same random numbers, with our two limits switched off, before its first counted run.
- *Changes we make:* scaling to [0, 1] is fitted on D_tr; the test fold is never passed; the number of classes comes from the data; the search stops at 3,040 evaluations; and the 50-gene limit below. One evaluation is one fitness computation of one particle, including those after a length change and in the two elite strategies.
- *Settings, as in the released code:* genes ranked by the maximal information coefficient (minepy 1.2.6, defaults) on D_tr and the top 30% kept; 5 blocks of 13, 19, 20, 21 and 27 particles (100 in total) with lengths of 1/5 to 5/5 of the kept genes; at most 100 iterations; w = 0.8; c = 1.49445; velocity in [−0.6, 0.6]; a gene is on if its position is above 0.6; exemplars renewed after more than 7 updates without improvement; lengths changed after 5 iterations without a new global best.
- *Objective, maximised:* 0.8 · balanced accuracy + 0.2 · distance score. The balanced accuracy is that of a 1-NN with Manhattan distance, leave-one-out on D_tr. This objective is part of the method, so it is kept, and the inner folds are not used.
- *50-gene limit:* whenever a particle is decoded and has more than 50 genes on, the 50 with the highest positions stay on. In the elite forward step, which draws genes before it sets positions, the 50 drawn genes with the highest draw probability stay on. Ties go to the higher MIC rank.
- *Where paper and code differ, the code is followed:* the paper keeps 70% of the genes, not 30%; it changes lengths after 9 iterations, not 5; its w falls from 0.9 to 0.4; its velocity follows the exemplar's best position, while the code uses the exemplar's best fitness value; the code leaves the distance score out of the initial evaluations and sets it to 0 for 45 genes or fewer; and in the two elite strategies the code scores the 1-NN on its own training samples, not leave-one-out, so these steps are accepted too easily. With our limit the distance score therefore acts only on panels of 46 to 50 genes.
- The evaluation limit ends the search after roughly 30 of the 100 iterations. The paper says so. minepy is an older package; the MIC ranks depend only on D_tr, so they may be computed once in a separate Python environment and stored.

**DRP-NSGA-II is replaced by EN-NSGA-II. [C24]** DRP-NSGA-II (Li et al. 2026, Biomedical Signal Processing and Control 124, 110647) is not re-implemented. The article is not open access, we had only a description at the level of its abstract, and we found no public code. That description names a composite rank and a mutation pool but does not define them, so any re-implementation would be our own invention under their name. The substitute is Elastic Net–guided NSGA-II (Subhani, Murali and Sanaboina 2026, Discover Computing 29, 528, doi 10.1007/s10791-026-10386-5). It is recent, has public code, and shares the base algorithm (NSGA-II) and two of the three ideas: a start guided by gene relevance and a guided mutation. It is not DRP-NSGA-II, and our results say nothing about DRP-NSGA-II. The repository demonstrates it on general benchmark data, not on microarrays.
- *Code:* `https://github.com/subhani6868/ElasticNet-NSGAII-FS`, commit `d608c92d43ca6b199bc1562a469f9905b2ba00ce` (2026-03-31), MIT licence. Its experiment script does not run as released (part of a function body is not indented), so the algorithm is re-implemented from the module files. All settings below come from this code; we could not open the article text when writing this, and the code is followed if the two differ.
- *Prior w:* `ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000)` on z-scored D_tr with the label coded 0/1; for more than two classes, one fit per class against the rest and the absolute weights are summed. w_j = (|β_j| + 10⁻¹²) / sum. If all weights are zero, w is uniform.
- *Three objectives, minimised:* f1 = mean over the inner folds of repeat 1 of the balanced 3-NN error; f2 = |s| / N; f3 = standard deviation (divisor K_in − 1) of that error over the same folds. The released code uses logistic regression, plain accuracy and three repeats; we use the classifier and folds of the other wrappers. One evaluation is one panel scored on all K_in folds.
- *Search:* population 60, 49 generations (60 + 49 · 60 = 3,000 evaluations), binary tournament on rank, then crowding distance; one-point crossover with probability 0.9; standard NSGA-II survival.
- *Two changes for this problem size:* the initial probability of gene j is min(1, 20 · (0.85·w_j + 0.15/N)) instead of the same expression without the factor 20, which would start with about one gene; and the mutation probability is (1 − w_j)/N instead of 0.10·(1 − w_j), which would switch on about 2,000 genes per child on the largest datasets. An empty panel gets the gene with the highest w.
- *50-gene limit:* after initialisation, crossover and mutation, and before the evaluation, a panel above 50 genes keeps the 50 with the highest w, ties by smaller gene index.
- *One panel from the Pareto front:* identical panels in the final non-dominated set are merged. Each objective is scaled to [0, 1] over the set (a constant objective becomes 0). The knee score of a panel is its distance to the straight line through the panel with the lowest f1 and the panel with the lowest f2. Among the 10 panels with the highest knee score, the one with the lowest 0.5·f1 + 0.25·f2 + 0.25·f3 (scaled values) is returned. All ties: fewer genes, then the lexicographically smaller list of gene indices. The test fold plays no part.

**RNA-seq cohorts.** `TCGA_STAD` and `TCGA_UCEC`, defined in section 5. No step that uses labels sees data outside the outer training part. The cohorts get the 9 rows of section 7 that are run on all 10 datasets, REF, v2 `srbpso`, the four arms of Study 2, the three selectors and the two recent methods, and after a GO the `_v3` baselines. Results are reported per cohort.

**Enrichment (exploratory, no pass or fail).** For REF and for mRMR, the 50 genes selected most often over all folds of runs 1–30 are tested, ties by smaller gene index. The background is all genes of the dataset that can be mapped. Tool: g:Profiler, sources GO:BP and KEGG, Benjamini–Hochberg FDR < 0.05; the database release is recorded. **[C18]** A microarray dataset is used only if at least 99% of its columns match exactly one probe of the original public series with correlation ≥ 0.999. RNA-seq cohorts are always used. Datasets that cannot be mapped are named in the paper.

## 11. Gate script

`analysis/g1_gate.py` reads only the JSON logs of the v3 pilot directory and of the v2 reference directory, computes the two criteria of G1 exactly as in section 6, reports the CPU-time ratio, and prints one of `GO-A`, `GO-B`, `NO-GO`. It stops with an error, without printing or writing a decision, if a run is missing, duplicated or outside 31–35, if a fold or a needed value is missing or not finite, if `test_bacc` does not match the logged predictions, if a log comes from the wrong configuration, or if the compared runs do not share the same data file and test folds. **[C25]** It is tested on synthetic logs, committed **in the same commit** as this file, and used unchanged. Every pilot and campaign log must come from a commit that descends from that commit. A second, independently written script must give the same decision.

## 12. Timing statement and disclosures

Decided before any outer-test result of a v3 arm or of any new arm of Studies 2 to 5 was computed. The date is the date of the commit.

What we already knew when we wrote this:
1. **The v2 results were known,** for all 7 old datasets, 18 methods and 30 runs. They include the overfitting of SR-BPSO and the ablations without seeding, redundancy term and mutation. The new objective, the choice of comparators, Study 4, the repair claims and the mutation rule were designed with this knowledge. On v2 means, SR-BPSO had lower BA than mRMR on 7 of 7 datasets and than Lasso-matched + 3-NN on 6 of 7, and lower stability than mRMR and Lasso-CV on 7 of 7.
2. **An earlier study existed.** A first 30-run study on colon, ALLAML, GLIOMA, lung and Prostate_GE finished on 2026-12-07 and used 3 inner folds. Its finding that the search overfits the inner folds led to the change from 3 to 5 inner folds in v2. The present design is therefore the third round on these five datasets.
3. **The pilot is not independent of the final test.** Runs 31–35 use new random splits, but the **same patients** of colon and GLI_85 as runs 1–30. This is why G2 is also reported without these two datasets.
4. **Technical probes with run 99 were made before this document.** They looked at priors, panel sizes, repair activity and speed, and computed no outer-test result. They showed that a soft penalty on the BPSO engine cannot reach 10 or 20 genes, which is why arm (d) uses the SR-BPSO engine. All later smoke and timing runs also use run 99.
5. **The gap can shrink for a trivial reason.** v2 minimises almost exactly the error used in the gap, and v3 does not. Part of a smaller gap may only mean a higher inner error. This is why G1 also requires a BA gain, and why the inner error and the BA are reported next to the gap.
6. **Only the three new microarray datasets and the RNA-seq cohorts are free of this prior knowledge.** Before the commit we downloaded them and looked at class sizes, duplicate samples, whether the splits can be built, and how many genes pass the expression filter. No selector or classifier was run on them.

**Changes after the commit.** This text is never edited, except that authors may fill in their own signature line. The pilot outcome and any change are added at the end under a dated heading, "Pilot outcome" or "Deviations", with the reason and what was already known. If a bug that affects results is found, it is logged, every affected arm is rerun, and the old and new results are both reported. If the work cannot be finished, the missing part is named in the paper; no arm, method or dataset is dropped silently.

---

## Items settled before the commit

Web sources were accessed on 2026-12-28.

| # | Item | Settled in | Source |
|---|---|---|---|
| 1 | Three new microarray files: SHA-256, sizes, classes, splits | 5 | fresh download from the scikit-feature address in section 5 |
| 2 | Two TCGA cohorts: source, release, classes, counts, SHA-256 | 5 | UCSC Xena GDC and Pan-Cancer Atlas hubs and their metadata files. Subtypes: TCGA, Nature 513:202–209 (2014), stomach; TCGA, Nature 497:67–73 (2013), endometrium; Cancer Cell 33:721–735 (2018), gastrointestinal classes |
| 3 | TCGA normalisation and gene filter | 5 | our choice; gene list from GENCODE release 36 |
| 4 | DRP-NSGA-II replaced by EN-NSGA-II; settings and choice of one panel | 10 | Crossref records of both articles; repository named in section 10 |
| 5 | MASA-PSO: code, version, licence, settings, 50-gene limit | 10 | article PDF at ijcai.org; repository named in section 10 |
| 6 | Settings of the three selectors | 9 | Guyon et al., Machine Learning 46:389–422 (2002); Meinshausen and Bühlmann, J. R. Stat. Soc. B 72:417–473 (2010); all numbers not in these papers are our choice |
| 7 | BPSO, BGWO, Unrepaired BPSO and Elastic Net on the new data: not run | 5, 7, 9 | decision of 2026-12-28 |
| 8 | Laptops | 5 | their owners and the v2 logs |

**Still open, without effect on any rule:** the CPU model of the 12-thread Windows laptop, and which laptop runs which dataset. Both are recorded with the runs.

## Drafting choices

These details were open or unclear when this document was written. They are binding from the commit like every other rule.

| | Choice |
|---|---|
| C1 | Seeds of inner repeats 2 and 3 |
| C2 | Factor ½ in the Brier score, so that it lies in [0, 1] |
| C3 | Order used by the consensus cap; fallback to the global best if the consensus is empty |
| C4 | v3-B uses one pool, from the mean of the per-fold priors |
| C5 | `srbpso_ipk`: particle split, run order, tie rules; budget of 3,080 instead of 3,040 evaluations |
| C6 | How the 20% hold-out and the control subsample are drawn; which data the repair and the final 3-NN use |
| C7 | A dataset where the v2 gap is not positive fails criterion 1 |
| C8 | The script's result is binding; when the pilot may be repeated |
| C9 | G2 uses separate Holm families for BA, stability, size and non-inferiority |
| C10 | In outcome Q the same advantage (size or stability) must hold against all three comparators |
| C11 | Handling of ties, zeros and rounding in the exact Wilcoxon test |
| C12 | Study 2 is one family of 8 tests, with the hold-out contrast on both metrics |
| C13 | Bootstrap settings for Cliff's δ |
| C14 | Methods not run on all 10 datasets are in no across-dataset family |
| C15 | The `_v3` baselines keep their v2 filters |
| C16 | The soft-penalty arm is exempt from the consensus cap |
| C17 | Software implementation of the SVM and the random forest |
| C18 | g:Profiler with Benjamini–Hochberg correction for the enrichment |
| C19 | Removal of the duplicate sample in Carcinom |
| C20 | The two TCGA cohorts, their classes, normalisation and gene filter |
| C21 | Four costly baselines are not run on the new data |
| C22 | Settings of the three selectors |
| C23 | MASA-PSO is ported from its released code, which is followed where it differs from the paper; how the two limits are applied |
| C24 | EN-NSGA-II in place of DRP-NSGA-II, its two changed probabilities, and the choice of one panel |
| C25 | Input checks of the gate script beyond missing runs |
| C26 | The rules bind from the commit, not from the signatures |

## Sign-off

The rules above are binding from the commit. The lines below record separately, for each author, whether and when that author agreed; an empty line means that the agreement has not been recorded yet. Adding a signature later is not a change to the rules.

By signing, I confirm that I have read this document, agree to the objective (section 1), the prior scope (section 3), the stability comparator (section 6), β = 1.0 (section 8) and the choices C1–C26, and that I had not seen any outer-test result of a new arm when I signed.

| Author | Signature | Date |
|---|---|---|
| Dame Abera | | |
| Abiy Hailu | | |
| Kaku Amsalu | | |
| Shmuye Ayalneh | | |
| Yamlak Negash | | |

## Pilot outcome (entered 31 December 2026)

This entry was written after all runs and tests of the campaign were finished. The decision itself was made by the gate script before the first confirmatory run.

- The pilot (runs 31–35 on colon and GLI_85) ran on 28 December 2026 at commit `fad67eb`. The gate script returned **NO-GO**: neither version met the gap criterion on either dataset, and the mean gain in balanced accuracy was −0.032 for `srbpso_v3a` and +0.013 for `srbpso_v3b` (0.02 was required).
- As section 6 prescribes, the reported method became `srbpso_ipk` and the final outcome is F.
- Logs: `results/logs_v3_pilot/`. Result file of the gate: `results/tables_v3/pilot_g1.json`.

## Deviations (entered 31 December 2026)

- **Enrichment not carried out.** The exploratory GO and KEGG analysis (Study 6) was not done, and no result of it is reported. The paper says so. The results of all other studies were known when this entry was written.
- **Two rounds of runs.** The three selectors of Study 3 and the two recent methods of Study 5 were implemented after the other arms and run at commit `1415ba0`; all other confirmatory runs used commit `fad67eb`. All planned runs of both rounds were completed.
