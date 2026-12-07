# Results summary: 30 independent runs, 5 datasets, 11 methods (1,650 runs)

Source of every number: `results/tables/comparison.csv`, `ablation.csv` and `per_run.csv`, built by
`python -m analysis.stats --ref srbpso` from the logs in `results/logs/`. Each value is the mean
over 30 runs of the per-run mean over the 5 outer folds. p-values: two-sided Wilcoxon signed-rank
test on the 30 paired runs, Holm-corrected per dataset.

## Headline findings

1. **SR-BPSO is the strongest optimiser of the training objective F (Eq. 3) on all five datasets.**
   It reaches the lowest mean F everywhere (optimality gap 0.00 pp on colon, ALLAML and Prostate_GE;
   0.01 pp on lung; 0.02 pp on GLIOMA, where another method reaches a lower F in some runs). Every
   paired fitness difference against Random Search, BPSO, BGWO and F-500+BPSO is significant on
   every dataset (Holm-corrected p ≤ 2.0e-7, except Random Search and F-500+BPSO on ALLAML: 3.5e-6). It also does this with the smallest
   subsets of any metaheuristic: 14–29 genes, against 194–227 for F-500+BPSO and 1,585–3,466 for BPSO.
   The convergence curves (`figures/convergence.svg`) show that it passes the final F of Random
   Search and BPSO within 7 iterations on every dataset. It passes BGWO's final F within 6
   iterations (70 on lung), and F-500+BPSO's within 3 to 15 iterations (48 on GLIOMA, 83 on lung).
   F-500+BPSO starts lower on every dataset except colon.

2. **Lower F does not translate into higher outer-fold test accuracy.** SR-BPSO ranks 6th or 7th
   of 9 rows on test accuracy on every dataset:

   | Dataset | SR-BPSO acc. | genes | Best test accuracy | genes |
   |---|--:|--:|---|--:|
   | colon | 0.7930 | 19.8 | Lasso-matched + 3-NN 0.8330 | 19 |
   | ALLAML | 0.8925 | 14.3 | F-500+BPSO 0.9672 | 194 |
   | GLIOMA | 0.7147 | 24.0 | BPSO 0.7933 | 2,116 |
   | lung | 0.9335 | 29.4 | Lasso-CV + 3-NN 0.9608 | 173 |
   | Prostate_GE | 0.8807 | 20.0 | Lasso-matched 0.9227 | 19 |

   At matched panel sizes (Lasso-matched: same gene count as SR-BPSO in the same run and fold):
   * with Lasso's own classifier, Lasso is more accurate on colon, ALLAML and Prostate_GE, and less
     accurate on GLIOMA and lung (all five differences significant, Holm p < 0.03);
   * with the same 3-NN classifier on Lasso's genes, Lasso is more accurate on 4 of 5 datasets
     (significant on colon, ALLAML, lung and Prostate_GE; GLIOMA not significant, p = 0.25).
   So at equal panel size, Lasso's genes generalise better than SR-BPSO's under the same classifier.
   SR-BPSO is significantly better than Random Search, BPSO and BGWO on fitness, but not on accuracy
   in general. **RQ1 is therefore answered negatively** for accuracy, positively for optimisation.

3. **Why: the wrapper objective overfits.** E_CV is a 3-fold inner CV on 40–162 training patients.
   SR-BPSO drives it to ~0 (ALLAML mean F = 0.0013, i.e. almost zero inner error) with ~14 genes, a
   subset chosen to fit those few validation patients; it generalises worse than larger or
   model-based panels. This is a limitation of the evaluation design (Section 4.3, internal
   validity), not a defect of the search.

## Ablation (RQ3), Delta F in percentage points vs. the full model

| Variant | colon | ALLAML | GLIOMA | lung | Prostate_GE | Verdict |
|---|--:|--:|--:|--:|--:|---|
| V1 w/o relevance seeding | +1.87 | +1.33 | +1.70 | +0.49 | +2.29 | large, significant everywhere |
| V2 w/o time-varying transfer | +0.47 | +0.06 | +0.61 | +0.27 | +0.36 | small, significant everywhere |
| V3 w/o sparsity repair | 0.00 | 0.00 | +0.01 | 0.00 | -0.01 | no effect (p ≥ 0.70) |
| V4 w/o redundancy phase | 0.00 | 0.00 | +0.02 | +0.01 | -0.01 | no effect (p ≥ 0.61) |
| V5 w/o stagnation mutation | +0.13 | +0.06 | -0.17 | +0.01 | -0.13 | mixed; significant only on Prostate_GE, where removing it *helps* |

**Why V3 and V4 do nothing:** the repair almost never fires. A mask exceeds K_max = 50 in only
0.09% (colon) to 3.2% (lung) of repair calls; the largest pre-repair mask is 60–72 genes. The
zero-velocity, relevance-seeded start (expected size k0 = 20) keeps the swarm far below the budget,
so the cardinality constraint is rarely active. Stagnation mutation is accepted in only 1–7 of
~900 attempts per dataset.

So the measured contribution comes from **relevance seeding** (by far the largest) and the
**time-varying V-shaped transfer**; the repair and mutation operators are inactive at these settings.

## Execution environments (for the paper's hardware statement)

| Dataset | Machine (from the logs) | Threads | Python |
|---|---|--:|---|
| colon, GLIOMA, Prostate_GE | Windows 11, Intel 11th-gen (family 6 model 140) laptop | 8 | 3.14.6 |
| ALLAML | Linux 6.8 (x86_64) | 8 | 3.14.3 |
| lung | Linux 7.2 (x86_64) | 16 | 3.14.10 |

All machines: NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1; identical dataset checksums. Every run
is fixed by its seed, so results do not depend on the machine; only wall-clock times do, and those
are comparable within a dataset (each dataset ran on one machine) but not across datasets.
CPU models, RAM: to be filled in from the team members' reports.

## Files for the paper

- `tables/comparison.tex`: Table 2 (all methods, all datasets)
- `tables/ablation.tex`: Table 3 (ablation)
- `tables/datasets.tex`: Table 4 (benchmark profiles)
- `figures/convergence.svg`: Figure: mean best-so-far F over 100 iterations (30 runs, ±1 std band)
- `figures/convergence_size.svg`: subset size of the best mask per iteration
- `figures/ablation_convergence.svg`: ablation trajectories
- `figures/box_accuracy.svg`, `figures/box_size.svg`: boxplots over 30 runs
- PNG copies of every figure for the slides
