# Running your share of the 30-run experiments

The 30 runs are split by dataset across the team's laptops. Every run is fixed by its seed, so
your laptop produces exactly the same numbers as any other; only the recorded run time differs.
That is why **each dataset runs completely on one laptop**.

| Dataset | Who runs it | Approx. time (8-thread laptop) |
|---------|-------------|------|
| colon | Person 1 - Dame (main laptop) | 15 min |
| GLIOMA | Person 1 - Dame (main laptop) | 25 min |
| Prostate_GE | Person 1 - Dame (main laptop, after GLIOMA) | 50-60 min |
| lung | Person 2 | 60-70 min |
| ALLAML | Person 3 | 45-50 min |

Each dataset runs 11 methods x 30 runs = 330 runs and takes about 1–1.5 hours on an 8-thread laptop.

## 1. Install (once)

You need Python 3.14 and git. Use these exact package versions, because they appear in the logs:

```bash
git clone https://github.com/dame-ab/ST-AI-UG-2026-A1-NIH-in-Solving-NP-Hard-G07-T04-SR-BPSO.git
cd ST-AI-UG-2026-A1-NIH-in-Solving-NP-Hard-G07-T04-SR-BPSO
pip install -r requirements.txt
```

## 2. Check that it works (about 1 minute)

```bash
python -m experiments.profile_datasets
python -m tests.test_core
python -m tests.test_srbpso
```

The first command downloads the five datasets. All tests must print `ok`.

## 3. Run your dataset

Replace `lung` with your dataset name (spelled exactly as in the table). Before you start:
plug the laptop in, turn off sleep, and close heavy programs.

```bash
python -u -m experiments.run --methods all --datasets lung --runs 1-30 > results/logs/campaign_lung.log 2>&1
```

* It uses all but one CPU thread. Add `--jobs 4` if you need the laptop for other work.
* If it stops (sleep, crash, closed window), run the **same command** again. Finished runs are
  skipped, so nothing is lost.
* It is done when `results/logs/<dataset>/` has 11 folders with 30 files each:

```bash
python -c "import pathlib,sys; d=pathlib.Path('results/logs')/sys.argv[1]; print({p.name: len(list(p.glob('run_*.json'))) for p in sorted(d.iterdir()) if p.is_dir()})" lung
```

## 4. Send the logs back

Push only your own dataset's folder and console log. Don't commit anything else.

```bash
git pull
git add results/logs/lung results/logs/campaign_lung.log
git commit -m "30-run logs: lung"
git push
```

If you can't push (no collaborator access), zip `results/logs/lung` and send it to Dame instead.

Also tell Dame your laptop's CPU model, number of cores and threads, RAM and operating system.
The paper has to report the hardware for every dataset.
