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

All 1,650 runs (5 datasets x 11 methods x 30 runs) are in `results/logs/`. Findings, tables and
figures: [results/RESULTS_SUMMARY.md](results/RESULTS_SUMMARY.md).

## Repository layout

```
common/        config, dataset loader, nested stratified CV, from-scratch 3-NN, wrapper fitness F (Eq. 3-4)
srbpso/        SR-BPSO: relevance seeding (Eqs. 5-6), sparsity repair (Alg. 2), engine (Alg. 1) + ablation switches
baselines/     B1 Lasso, B2 Random Search, B3 BPSO, B4 BGWO, B5 F-500+BPSO
experiments/   method registry, 30-run runner, dataset profiling
analysis/      Wilcoxon signed-rank + Holm statistics, LaTeX/CSV tables, SVG figures
configs/       default.json - the fixed settings of paper Table 3
tests/         sanity tests of the shared infrastructure
data/raw/      downloaded scikit-feature .mat files (not committed; fetched automatically)
results/       logs/ (one JSON per dataset x method x run), tables/, figures/
```

## Setup

Python 3.14 is required, along with NumPy, SciPy, scikit-learn, and matplotlib:

```bash
pip install -r requirements.txt
```

## Reproducing the experiments

Team members running their share of the 30 runs: follow [TEAM_RUNS.md](TEAM_RUNS.md).

All commands run from the repository root.

```bash
# 1. Download the five benchmark datasets and regenerate Table 4 of the paper
python -m experiments.profile_datasets

# 2. sanity tests (test_srbpso reproduces the numerical walkthrough, paper Table 2)
python -m tests.test_core
python -m tests.test_srbpso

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

## Constraints

- No metaheuristic libraries (DEAP, NiaPy, PySwarms). All optimisers and the 3-NN wrapper are NumPy.
- scikit-learn is used only for the Lasso baseline (B1) and the stratified fold generator.
- SciPy is used only to read `.mat` files and to compute the Wilcoxon tests.
- matplotlib is used only to draw the figures.
