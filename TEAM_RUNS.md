# Running your share of campaign v2 (Phase 2 revision)

Campaign v2 runs **18 methods × 30 runs on 7 datasets** with the frozen v2 configuration
(`configs/default.json`; see REVISION_PLAN.md, decisions D1–D16). Every run is fixed by its seed,
so your laptop produces exactly the same numbers as any other; only the recorded run time differs.
That is why **each dataset runs completely on one laptop**: run times are then comparable between
methods within a dataset.

## Who runs what

The split balances the cost measured in a pilot run (runs 1–2 of every method on every dataset,
18–19 Dec 2026, on an Intel i5-12500H laptop, 12 cores / 16 threads, 15 workers): about 62–67
CPU-hours per person. Times are for that laptop; on an 8-thread laptop expect roughly twice as long.

| Member | Dataset(s), in this order | CPU-hours (30 runs) | Wall time, 16-thread laptop | Wall time, 8-thread laptop |
|---|---|---|---|---|
| Yamlak | GLI_85 | 63 | about 4–5 h | about 8–10 h |
| Kaku | CLL_SUB_111 | 62 | about 4–5 h | about 8–10 h |
| Dame | lung, then GLIOMA | 50 + 17 = 67 | about 5 h | about 9–10 h |
| Shmuye | Prostate_GE, then ALLAML, then colon | 30 + 24 + 9 = 63 | about 4–5 h | about 8–10 h |

Everyone starts from run 1 (the pilot logs are not used).
Run your datasets **one after the other**, never two at the same time.

If your laptop has fewer than 8 threads or you cannot leave it running for that long, say so in the
group chat **before** you start, so we can swap datasets. The two slowest methods are BPSO (uncapped
and unrepaired) and Elastic Net; they run last, so most methods finish early.

Measured minutes per run (one laptop, 15 parallel workers; all 5 outer folds):

| Method | colon | ALLAML | GLIOMA | lung | Prostate_GE | GLI_85 | CLL_SUB_111 |
|---|--:|--:|--:|--:|--:|--:|--:|
| SR-BPSO | 0.7 | 1.0 | 0.8 | 2.0 | 1.2 | 2.1 | 1.6 |
| V1–V6, H1, H2 (each) | 0.7–1.3 | 0.9–1.6 | 0.9–1.3 | 2.3–2.9 | 1.2–1.7 | 2.2–2.8 | 1.6–2.3 |
| Random Search | 0.6 | 0.7 | 0.6 | 1.9 | 0.8 | 0.7 | 1.0 |
| mRMR + 3-NN | 0.1 | 0.2 | 0.2 | 0.2 | 0.2 | 0.9 | 0.5 |
| mRMR-BLO (Sahu 2026) | 0.8 | 0.8 | 0.7 | 1.4 | 0.7 | 0.8 | 0.7 |
| F-500+BPSO | 1.3 | 2.0 | 1.6 | 5.9 | 2.9 | 2.7 | 3.3 |
| Lasso | 1.2 | 4.2 | 7.9 | 18.6 | 4.3 | 12.0 | 21.8 |
| Elastic Net | 2.0 | 8.3 | 7.3 | 19.1 | 11.7 | 22.7 | 26.9 |
| BGWO | 0.8 | 2.3 | 1.1 | 3.5 | 3.1 | 12.0 | 9.4 |
| BPSO | 2.0 | 7.1 | 2.3 | 10.9 | 10.1 | 29.0 | 23.0 |
| Unrepaired BPSO | 1.2 | 10.4 | 2.6 | 14.6 | 12.8 | 22.9 | 18.8 |

## 1. Install (once)

You need Python 3.14 and git. Use these exact package versions, because they appear in the logs:

```bash
git clone https://github.com/dame-ab/ST-AI-UG-2026-A1-NIH-in-Solving-NP-Hard-G07-T04-SR-BPSO.git
cd ST-AI-UG-2026-A1-NIH-in-Solving-NP-Hard-G07-T04-SR-BPSO
pip install -r requirements.txt
```

Already have a clone? Update it instead: `git pull`.

## 2. Check that it works (a few minutes)

```bash
python -m experiments.profile_datasets
python -m tests.test_core
python -m tests.test_srbpso
python -m tests.test_operators
python -m tests.test_metrics
python -m tests.test_v2
python -m tests.test_baselines_v2
```

The first command downloads the seven datasets (GLI_85 and CLL_SUB_111 are 6–9 MB each). Every test
must print `ok`. If one does not, stop and post the output in the group chat.

## 3. Run your dataset

Replace `lung` with your dataset name, spelled exactly as in the table. Before you start: plug the
laptop in, turn off sleep, and close heavy programs.

```bash
python -u -m experiments.run --methods all --datasets lung --runs 1-30 > results/logs_v2/campaign_lung.log 2>&1
```

* The default configuration is v2, so the logs go to `results/logs_v2/` (never to `results/logs/`,
  which holds the first submission).
* It uses all but one CPU thread. Add `--jobs 4` if you need the laptop for other work.
* If it stops (sleep, crash, closed window), run the **same command** again. Finished runs are
  skipped, so nothing is lost.
* Progress: `grep -c ' t=' results/logs_v2/campaign_lung.log` counts finished runs (540 per dataset).
* It is done when `results/logs_v2/<dataset>/` has 18 folders with 30 files each:

```bash
python -c "import pathlib,sys; d=pathlib.Path('results/logs_v2')/sys.argv[1]; print({p.name: len(list(p.glob('run_*.json'))) for p in sorted(d.iterdir()) if p.is_dir()})" lung
```

## 4. Send the logs back

Push only your own dataset's folder and console log. Don't commit anything else.

```bash
git pull
git add results/logs_v2/lung results/logs_v2/campaign_lung.log
git commit -m "campaign v2 logs: lung (30 runs, 18 methods)"
git push
```

If you can't push (no collaborator access), zip `results/logs_v2/lung` and send it to Dame instead.

Also post your laptop's CPU model, number of cores and threads, RAM and operating system in the
group chat (on Linux: `lscpu`, `free -g`, `uname -sr`). The paper reports the hardware for every
dataset. The software versions are recorded automatically in every run log.
