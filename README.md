# ST-AI-UG-2026-A1-NIH-in-Solving-NP-Hard-G07-T04-SR-BPSO

**Sparsity-Repaired Binary Particle Swarm Optimization (SR-BPSO) for Ultra-High-Dimensional Microarray Feature Selection**

AAU SITE · Selected Topics in AI (ST-AI-2026) · Assignment 2 · Group 07 · Topic 04: Ultra-High Dimensional Feature Selection

| # | Name | Student ID |
|---|------|------------|
| 1 | Abiy Hailu | UGR/8730/15 |
| 2 | Dame Abera | UGR/0123/15 |
| 3 | Kaku Amsalu | UGR/3710/15 |
| 4 | Shmuye Ayalneh | UGR/7284/15 |
| 5 | Yamlak Negash | UGR/2910/15 |

## Results

**Results of the current paper:** the main experiments are campaign v2
([summary](results/RESULTS_SUMMARY_v2.md), logs in `results/logs_v2/`), and the pre-registered
extension is campaign v3 ([summary](results/RESULTS_SUMMARY_v3.md), logs in `results/logs_v3/`,
plan in [PREREGISTRATION_v3.md](PREREGISTRATION_v3.md)). The rest of this section describes the
earlier campaign v1.

All 1,650 runs (5 datasets x 11 methods x 30 runs) are in `results/logs/`. Every value below is
the mean over 30 runs of the per-run mean over 5 outer folds. The p-values come from two-sided
Wilcoxon signed-rank tests on the 30 paired runs, Holm-corrected per dataset. Full tables:
[`results/tables/`](results/tables/); detailed findings:
[results/RESULTS_SUMMARY.md](results/RESULTS_SUMMARY.md).

**Outer-fold test accuracy (number of selected genes in brackets)**

| Method | colon | ALLAML | GLIOMA | lung | Prostate_GE |
|---|--:|--:|--:|--:|--:|
| **SR-BPSO (ours)** | 0.793 (19.8) | 0.893 (14.3) | 0.715 (24.0) | 0.934 (29.4) | 0.881 (20.0) |
| Random Search | 0.732 (24.0) | 0.840 (23.6) | 0.711 (31.9) | 0.912 (40.0) | 0.829 (23.3) |
| BPSO | 0.747 (959) | 0.846 (3,466) | **0.793** (2,116) | 0.959 (1,585) | 0.828 (2,933) |
| BGWO | 0.767 (202) | 0.869 (879) | 0.781 (452) | 0.953 (338) | 0.828 (831) |
| F-500+BPSO | 0.826 (225) | **0.967** (194) | 0.734 (227) | 0.951 (218) | 0.906 (221) |
| Lasso-CV | 0.806 (42.4) | 0.959 (60.7) | 0.699 (239) | 0.957 (173) | 0.917 (48.3) |
| Lasso-CV + 3-NN | 0.826 (42.4) | 0.943 (60.7) | 0.777 (239) | **0.961** (173) | 0.905 (48.3) |
| Lasso-matched | 0.817 (19.1) | 0.942 (13.6) | 0.641 (21.3) | 0.914 (27.1) | **0.923** (18.7) |
| Lasso-matched + 3-NN | **0.833** (19.1) | 0.940 (13.6) | 0.726 (21.3) | 0.945 (27.1) | 0.905 (18.7) |

**Training fitness F (lower is better) and optimality gap in percentage points**

| Method | colon | ALLAML | GLIOMA | lung | Prostate_GE |
|---|--:|--:|--:|--:|--:|
| **SR-BPSO (ours)** | **0.0208** (0.00) | **0.0013** (0.00) | **0.0476** (0.02) | **0.0130** (0.01) | **0.0263** (0.00) |
| Random Search | 0.1091 (8.83) | 0.0732 (7.19) | 0.1317 (8.43) | 0.0434 (3.06) | 0.0985 (7.23) |
| BPSO | 0.1688 (14.81) | 0.1123 (11.10) | 0.1743 (12.69) | 0.0328 (1.99) | 0.1286 (10.24) |
| BGWO | 0.0710 (5.03) | 0.0453 (4.40) | 0.1135 (6.61) | 0.0182 (0.53) | 0.0636 (3.73) |
| F-500+BPSO | 0.0713 (5.05) | 0.0071 (0.59) | 0.0697 (2.23) | 0.0170 (0.41) | 0.0522 (2.60) |

**Ablation: change in F when one operator is removed (pp; positive = worse)**

| Variant | colon | ALLAML | GLIOMA | lung | Prostate_GE |
|---|--:|--:|--:|--:|--:|
| V1 w/o relevance seeding | +1.87* | +1.33* | +1.70* | +0.49* | +2.29* |
| V2 w/o time-varying transfer | +0.47* | +0.06* | +0.61* | +0.27* | +0.36* |
| V3 w/o sparsity repair | 0.00 | 0.00 | +0.01 | 0.00 | -0.01 |
| V4 w/o redundancy phase | 0.00 | 0.00 | +0.02 | +0.01 | -0.01 |
| V5 w/o stagnation mutation | +0.13 | +0.06 | -0.17 | +0.01 | -0.13* |

\* significant (Holm-corrected p < 0.05).

**Findings**

1. **Optimisation:** SR-BPSO reaches the lowest fitness on all five datasets with 14-29 genes. It
   is significantly better than every metaheuristic baseline (p <= 3.5e-6), and 1.2-14.6 times
   faster than the other swarm wrappers.
2. **Accuracy:** lower fitness does not give higher test accuracy. SR-BPSO ranks 6th-7th of 9 on
   every dataset. At the same panel size and with the same 3-NN classifier, Lasso's genes are
   more accurate on 4 of 5 datasets. The cause is overfitting of the small 3-fold inner CV that
   the wrapper optimises.
3. **Ablation:** the gain comes from relevance seeding (V1) and, to a lesser degree, the
   time-varying transfer (V2). The sparsity repair is almost never active: a particle exceeds
   K_max = 50 in only 0.09-3.2 % of repair calls. Stagnation mutation succeeds in 1-7 of ~900
   attempts per dataset.

![Convergence](results/figures/convergence.svg)

Figures (SVG with PNG copies) are in [`results/figures/`](results/figures/): convergence,
subset-size trajectories, ablation convergence, and accuracy and subset-size boxplots.

## Team and contributions

Group G07, Topic 04: School of Information Technology and Engineering (SITE), Addis Ababa University.

All members took part in the literature review (Sec. 2). Campaign v1 is the first version of the
project, v2 the main experiments of the current paper, and v3 its pre-registered extension.

| Member | Implementation | Experiments | Analysis, writing and presentation |
|---|---|---|---|
| Dame Abera | v1 lead: SR-BPSO engine, first baselines, 30-run runner, statistics and plots | v1: colon, GLIOMA, Prostate_GE; v3: TCGA_STAD, TOX_171 | v1 results tables, figures and summary |
| Abiy Hailu | v2: ReliefF prior, mRMR repair, hybrids, new baselines, stability and rank statistics | v1: lung; v2: runs 1–2 of colon, ALLAML, Prostate_GE and GLI_85; v3: SMK_CAN_187, CLL_SUB_111, Prostate_GE | v2 statistics, tables and figures; LaTeX |
| Kaku Amsalu | v3: analysis plan, new variants, selectors and recent methods, test scripts; offline operator tests | v1: ALLAML; v2: CLL_SUB_111, lung, GLIOMA; v3: pilot, Carcinom, GLI_85 | table verification; v3 statistics and tables; paper text of the extension |
| Shmuye Ayalneh | code review (Sec. 3 against the code) | v2: colon, ALLAML, Prostate_GE; v3: colon, ALLAML, GLIOMA, lung | results analysis; README |
| Yamlak Negash | generalisation-gap and gene-stability scripts; code comments | v2: GLI_85; v3: TCGA_UCEC | draft of Sec. 4.2–5; proofreading; slides |

## Repository layout

```
common/        config, dataset loader, nested stratified CV, from-scratch 3-NN, wrapper fitness F (Eq. 3-4)
srbpso/        SR-BPSO: relevance seeding (Eqs. 5-6), sparsity repair (Alg. 2), engine (Alg. 1) + ablation switches
baselines/     B1 Lasso, B2 Random Search, B3 BPSO, B4 BGWO, B5 F-500+BPSO
experiments/   method registry, 30-run runner, dataset profiling
analysis/      Wilcoxon signed-rank + Holm statistics, LaTeX/CSV tables, SVG figures
configs/       default.json - the fixed settings of paper Table 3
tests/         infrastructure, SR-BPSO walkthrough (Table 2) and offline operator tests
data/raw/      downloaded scikit-feature .mat files (not committed; fetched automatically)
results/       logs/ (one JSON per dataset x method x run), tables/, figures/
```

## Setup

Python 3.14 is required, along with NumPy, SciPy, scikit-learn, and matplotlib:

```bash
pip install -r requirements.txt
```

## Reproducing the experiments

Team members running their share of campaign v2: follow [TEAM_RUNS.md](TEAM_RUNS.md).

All commands run from the repository root.

```bash
# 1. Download the five benchmark datasets and regenerate Table 4 of the paper
python -m experiments.profile_datasets

# 2. sanity tests (test_srbpso reproduces the numerical walkthrough, paper Table 2).
#    test_core and test_srbpso load the datasets (downloaded on first use, so they need network);
#    test_operators uses synthetic data only and runs offline.
python -m tests.test_core
python -m tests.test_srbpso
python -m tests.test_operators
python -m tests.test_metrics   # Phase 2: balanced accuracy, stability, Friedman/Nemenyi (offline)
python -m tests.test_v2        # Phase 2: ReliefF, mRMR repair, biased flips, hybrids, leakage check (offline)

# 3. 30 independent runs (resumable: finished runs are skipped)
python -m experiments.run --methods main --datasets all --runs 1-30 --jobs 8
python -m experiments.run --methods ablation --datasets all --runs 1-30 --jobs 8

# 4. statistics and tables (SR-BPSO is the reference of the paired tests)
python -m analysis.stats --ref srbpso

# 5. SVG figures (add --png for PNG copies)
python -m analysis.plots --ref srbpso
```

### Protocol (paper Section 4.1, Table 3)

* For each run q in 1..30, perform an outer stratified split into K_out = min(5, n_min) folds and an inner split into   K_in = min(3, n_min_tr) folds, using seed q for both. Every optimiser in outer fold f uses seed 100 q + f.
  All methods share the splits, so results are paired by run for the Wilcoxon test.
* Only the outer-training part is used during the search (relevance, z-scoring, wrapper);
  the outer test fold is used once, by a 3-NN trained on the selected genes.
* Each run writes `results/logs/<dataset>/<method>/run_<q>.json` with every fold's test accuracy,
  selected genes, fitness, best-so-far curve, subset-size curve, evaluation count, wall-clock time,
  and the configuration and software environment.
* Lasso logs its whole regularisation path, so the *Lasso-matched* operating point (support size
  closest to, and not above, SR-BPSO's subset size in the same run and fold) is computed afterwards
  in `analysis/stats.py` without refitting.
* Each run is pinned to one BLAS thread; runs are distributed over processes.

## Methods and ablation variants

| Name | Method | Notes |
|------|--------|-------|
| `srbpso` | SR-BPSO (ours) | Algorithm 1, Table 3 settings |
| `lasso` | B1 Lasso | expands to Lasso-CV / Lasso-matched, each with Lasso and 3-NN classifiers |
| `random_search` | B2 Random Search | 3,040 masks, size ~ U{1..K_max} |
| `bpso` | B3 binary PSO | S-shaped transfer, Bernoulli(0.5) init, penalty-only sparsity |
| `bgwo` | B4 binary GWO | GWO update + sigmoid binarisation, penalty-only sparsity |
| `f500_bpso` | B5 F-500 + BPSO | B3 on the 500 top-ANOVA genes |
| `srbpso_V1`..`V5` | ablations | w/o seeding, time-varying transfer, repair, redundancy phase, mutation |

## Coding standards

Contributions follow these conventions (editor settings are in [`.editorconfig`](.editorconfig)):

- **Style:** PEP 8, 4-space indentation, lines up to 120 characters. Every module with code
  starts with `from __future__ import annotations`; package `__init__.py` files hold only a
  docstring.
- **Docstrings:** every module, public class and public function has one. Module docstrings name
  the paper section or equation they implement; function docstrings use `Args:` / `Returns:` /
  `Raises:` sections where the arguments are not obvious.
- **Paper notation:** variable names follow the paper (`P`, `T`, `K_max`, `phi`, `S`, `V`), so the
  code can be checked line by line against Algorithm 1 and Algorithm 2.
- **Reproducibility:** all randomness comes from the `numpy.random.Generator` passed in (seed
  100 q + f); no module-level random state. Fixed settings live only in `configs/default.json`.
- **No leakage:** a method may only see the outer-training part; the outer test fold is used once,
  by the runner.
- **Behaviour changes** to an optimiser invalidate the committed logs in `results/logs/`; re-run
  the affected methods before committing such a change. Documentation-only changes must leave
  `python -m analysis.stats` output unchanged.

## Constraints

- No metaheuristic libraries (DEAP, NiaPy, PySwarms). All optimisers and the 3-NN wrapper are NumPy.
- scikit-learn is used only for the Lasso baseline (B1) and the stratified fold generator.
- SciPy is used only to read `.mat` files and to compute the Wilcoxon tests.
- matplotlib is used only to draw the figures.
