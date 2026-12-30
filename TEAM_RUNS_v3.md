# Running campaign v3 in parallel

This guide says who runs what, with which commands, and what to do when something fails.
The rules of the experiment are in `PREREGISTRATION_v3.md`. If the two ever disagree, stop and ask; the pre-registration wins.

Times marked "estimate" were calculated, not measured. Section 11 shows how.

## 1. Summary

1. The group settles the two points of **section 10**. Kaku pushes the branch and posts its commit.
2. Everyone does the setup (section 3) and posts the CPU, RAM and speed score. The group applies the swap rule below. Kaku posts the **go message**.
3. **Kaku runs the pilot** (about 10 minutes) and posts one word: GO-A, GO-B or NO-GO.
4. **Everyone else starts wave 1 at the same time.** Wave 1 does not depend on the pilot.
5. When wave 1 is done and the word is posted, everyone starts wave 2.
6. Everyone sends the logs back (section 7).

**Who runs what.** Hours are estimates of the wall time. They assume that no swap (below) is needed.

| Member | Datasets | `--jobs` | Wave 1 (start now) | Total if GO-A | Total if GO-B | Total if NO-GO |
|---|---|--:|--:|--:|--:|--:|
| Abiy | SMK_CAN_187, CLL_SUB_111, Prostate_GE | 15 (with 16 GiB) | 1–2 h | 22–29 h | 6–8 h | 4–5 h |
| Yamlak | TCGA_UCEC | 9 (with 16 GiB) | 8–12 h | 11–17 h | 11–17 h | 8–12 h |
| Dame | TCGA_STAD, TOX_171 | 7 (with 8 threads) | 8–11 h | 17–23 h | 14–18 h | 9–12 h |
| Kaku | **pilot**, then Carcinom, GLI_85 | 7 | 4 h | 19 h | 9 h | 6 h |
| Shmuye | lung, ALLAML, colon, GLIOMA | 3 | 1 h | 21 h | 15 h | 3 h |

* "Total" includes wave 1. It does not include setup or breaks.
* **Abiy:** Intel Core i5-12500H (12 cores, 16 threads), 16 GB RAM, Linux. It has the slowest dataset, SMK_CAN_187. Its speed is assumed, not measured.
* **Yamlak:** a 12-thread Windows 11 laptop. It may be the strongest one, but the speed we can derive from the v2 logs does not show that. **The speed test decides** (swap rule 1). TCGA_UCEC needs the most memory per process.
* **Dame:** Intel Core i7-1165G7 (4 cores, 8 threads), 19.7 GiB RAM, Windows 11 Pro. Use `--jobs 7` and the Windows commands. The speed is not measured yet: the short times assume speed 4, the long times speed 3.

**Swap rule. Decide it once, before the go message.** Use the speed score from 3.4 and `ram_gib` from 3.3. Check the three lines in this order:

1. **Yamlak has a higher speed score than Abiy, and at least 11 GiB RAM:** Yamlak and Abiy exchange their complete shares.
2. **If line 1 does not apply, and Yamlak has less than 11 GiB RAM or a score below 3.0:** Yamlak and Kaku exchange TCGA_UCEC and Carcinom.
3. **Dame has less than 11 GiB RAM or a score below 3.0:** Dame gives TCGA_STAD to the member with SMK_CAN_187, and gets CLL_SUB_111 and Prostate_GE from that member.

If a laptop is missing completely, or a new owner of a TCGA dataset has less than 11 GiB RAM, stop and ask. After a swap, calculate `--jobs` again (2.1). The go message names the final datasets of every member. After it, one dataset stays on one laptop, and only a dataset that nobody has started may still move.

## 2. Check your laptop, and rules that protect the results

### 2.1 Check your laptop (1 minute)

Post the output in the group chat. It must name the CPU, threads, RAM and free disk space.

Linux:

```bash
lscpu | grep -E 'Model name|^CPU\(s\)'; free -g | head -2; df -h ~ | tail -1
```

Windows 11 (PowerShell):

```powershell
Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors
[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
[math]::Round((Get-PSDrive C).Free / 1GB, 1)
```

You need **5 GB of free disk space**.

`--jobs` is the number of runs that work at the same time. Take the **smaller** of these two numbers:

* threads minus 1;
* (RAM in GiB − 4) divided by the memory per process, rounded down. Memory per process: **1.3** for a share with TCGA_UCEC, **1.0** with TCGA_STAD, **0.75** with SMK_CAN_187, **0.5** for all others. If a share has several of them, use the largest number.

Example: 16 GiB with TCGA_UCEC gives (16 − 4) / 1.3 = 9.2. With 12 threads the other limit is 11, so use 9. Laptops often show a little less RAM than they were sold with. Use the number that is shown.
`--jobs` never changes a result. It changes only speed and memory.

### 2.2 Rules

1. **Exact library versions.** Use the versions in `requirements.txt` and Python 3.14. The runner refuses other library versions.
2. **One commit for everyone.** Use the commit in the go message. Check it with `git rev-parse HEAD`.
3. **While a run command works, do not** pull, commit, merge, rebase or switch branches. The runner notices a new commit and stops.
4. **Never edit code, settings or `PREREGISTRATION_v3.md`.** This includes signature lines: a changed tracked file blocks every start.
5. **No system updates and no planned restarts** until your share is done.
6. **Never look for scores before the end.** The console log contains them (`acc=`). Do not open it. Use the progress commands.
7. **Never decide anything from a score.** Do not stop, repeat or drop a run because of its result.
8. **Never touch** `results/logs/`, `results/logs_v2/` or any other old result.
9. **One dataset, one laptop.** Never split a dataset between two laptops. The pilot is separate: its runs 31–35 stay on Kaku's laptop.
10. **Run only one run command at a time** on a laptop.
11. **Never use** `--overwrite` or `--allow-dirty`.

## 3. Setup

Make a **new clone in a new folder**, even if you have an old one. Do not put it in a synchronised folder such as OneDrive.
You need git and Python 3.14. The downloads are about 210 MB of data and a few hundred MB of libraries.

### 3.1 Linux

```bash
cd ~
git clone --branch revision-v3 https://github.com/dame-ab/ST-AI-UG-2026-A1-NIH-in-Solving-NP-Hard-G07-T04-SR-BPSO.git srbpso-v3
cd ~/srbpso-v3
git rev-parse HEAD
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m common.data
```

`git rev-parse HEAD` must print the commit that Kaku posted.

If `python3.14` is not found on Ubuntu 24.04:

```bash
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt install python3.14 python3.14-venv
```

**Power:** plug the laptop in. The run commands in section 5 start with `systemd-inhibit`, which blocks sleep and lid-close while they work. Also set the power mode to "Performance" if your system offers it.

### 3.2 Windows 11 (PowerShell)

The v3 code has **never been run on Windows**. The v2 code has. Do the trial in 3.4 with care: it is there to find problems before they cost hours.

If Python 3.14 or git is missing:

```powershell
winget install Python.Python.3.14
winget install Git.Git
```

Close PowerShell, open it again, and then:

```powershell
cd C:\
git clone -c core.autocrlf=false --branch revision-v3 https://github.com/dame-ab/ST-AI-UG-2026-A1-NIH-in-Solving-NP-Hard-G07-T04-SR-BPSO.git srbpso-v3
cd C:\srbpso-v3
git rev-parse HEAD
py -3.14 -m venv .venv
$env:PATH = "C:\srbpso-v3\.venv\Scripts;$env:PATH"
$env:PYTHONUTF8 = "1"
python --version
python -m pip install -r requirements.txt
python -m common.data
```

`git rev-parse HEAD` must print the commit that Kaku posted. `python --version` must print 3.14. The `$env:` lines are needed in **every** new PowerShell window.

**Power:** plug the laptop in. Then switch off sleep, hibernation and lid-close while it is plugged in:

```powershell
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0
powercfg /setactive SCHEME_CURRENT
```

In Settings: set the power mode to **Best performance**, and under Windows Update choose **Pause updates** for one week or more.

### 3.3 Checks (both systems)

`python -m common.data` must print 12 lines with `ok`, one per dataset. Then:

```text
python -c "import os; from common.provenance import hardware, git_state, library_mismatches; print(hardware(), os.cpu_count(), 'threads'); print('clean code:', git_state().clean, '| wrong libraries:', library_mismatches())"
```

The last line must be `clean code: True | wrong libraries: []`.

Now the tests. They take about 2 minutes on an 8-thread laptop.

Linux:

```bash
for t in core srbpso operators metrics v2 baselines_v2 g1_gate v3_core v3_data v3_robustness v3_stats; do python -m tests.test_$t || echo "TEST FAILED: $t"; done
```

Windows:

```powershell
foreach ($t in "core","srbpso","operators","metrics","v2","baselines_v2","g1_gate","v3_core","v3_data","v3_robustness","v3_stats") { python -m "tests.test_$t"; if ($LASTEXITCODE) { "TEST FAILED: $t" } }
```

Every line must start with `ok`. On Linux there are 208 of them. Windows may print one or two `skipped` lines. `TEST FAILED` means: stop and send the output (3.5).

### 3.4 Trial (both systems, a few minutes)

Run 99 is only for tests. It is written outside the project folder and is never analysed.

```text
python -u -m experiments.run --methods pilot --datasets colon --runs 99 --jobs 2 --log-dir ../srbpso-trial/v3
python -m analysis.progress --log-dir ../srbpso-trial/v3 --datasets colon --methods pilot --runs 99
```

Expected (order and times differ):

```text
3 task(s) to run on 2 worker(s)
colon        mrmr             run 99  acc=...  |s|=...  t=0.1s
colon        srbpso_v3a       run 99  acc=...  |s|=...  t=4.8s
colon        srbpso_v3b       run 99  acc=...  |s|=...  t=5.1s
colon
  srbpso_v3a                   1/1
  srbpso_v3b                   1/1
  mrmr                         1/1
3/3 runs finished: COMPLETE
```

`t` is the time of one fold. A run has 5 folds.

Next, the speed test. Replace `JOBS` (twice) with your number from 2.1.

```text
python -u -m experiments.run --methods srbpso srbpso_ip srbpso_ipx srbpso_ipx_ctl --datasets GLI_85 CLL_SUB_111 lung --config configs/v3.json --runs 99 --jobs JOBS --log-dir ../srbpso-trial/speed
python -c "import json,pathlib,sys; t=[json.loads(p.read_text())['summary']['time_s'] for p in pathlib.Path(sys.argv[1]).rglob('run_99.json')]; print(len(t),'logs, speed score', round(min(12,int(sys.argv[2]))*66.6/sum(t),1))" ../srbpso-trial/speed JOBS
```

It must say `12 logs`. Post the speed score in the group chat. It is a rough number: 3.0 is Kaku's laptop with 3 jobs. The plan expects about 6 for Abiy, 3.3 to 5 for Yamlak, 3 to 4 for Dame, 4.4 for Kaku and 2.1 for Shmuye.

* The scores of Abiy, Yamlak and Dame decide the **swap rule** in section 1.
* **Anyone 25% or more below the plan:** check the power plug, the power mode and other programs first. Repeat the test with a new `--log-dir`. Only the repeated score counts.

### 3.5 If the setup or the trial fails

Do not repair the code. Send this to the group chat:

1. the command and its **complete** output as text;
2. the output of the first check in 3.3;
3. the output of `git rev-parse HEAD`, `git status --short` and `python -m pip list`.

## 4. Pilot (Kaku only)

The pilot is runs 31–35 on colon and GLI_85: 50 runs, about 10 minutes (estimate). Everything runs on Kaku's laptop, because the time ratio in the gate script needs one laptop. **Do it before Kaku's wave 1.**

```bash
cd ~/srbpso-v3
source .venv/bin/activate
mkdir -p results/logs_v3_pilot
systemd-inhibit --what=idle:sleep:handle-lid-switch python -u -m experiments.run --methods pilot --jobs 7 >> results/logs_v3_pilot/console.log 2>&1
systemd-inhibit --what=idle:sleep:handle-lid-switch python -u -m experiments.run --methods pilot_v2ref --jobs 7 >> results/logs_v3_pilot/console.log 2>&1
```

Check that it is complete. Both commands must end with `COMPLETE` (30/30 and 20/20):

```bash
python -m analysis.progress --log-dir results/logs_v3_pilot/v3 --datasets colon GLI_85 --methods pilot
python -m analysis.progress --log-dir results/logs_v3_pilot/v2ref --datasets colon GLI_85 --methods pilot_v2ref
```

If one says `INCOMPLETE`, run the same run command again. Then the gate, **once**:

```bash
python -m analysis.g1_gate --v3-dir results/logs_v3_pilot/v3 --v2-dir results/logs_v3_pilot/v2ref --out results/tables_v3_pilot/g1.json
```

Then the second, independently written script on the same logs:

```bash
python tools/check_g1_independent.py --v3-dir results/logs_v3_pilot/v3 --v2-dir results/logs_v3_pilot/v2ref --g1-json results/tables_v3_pilot/g1.json; echo "exit $?"
```

* It must end with the same word and `exit 0`. If it says `exit 1` (different decision) or `exit 2` (input refused), **post no decision and start no wave 2**. Send both outputs to the group. Do not change a script or a log.
* The **last line** of the gate script is `GO-A`, `GO-B` or `NO-GO`. If both scripts agree, post exactly that word and the commit. Do not post the numbers above it.
* **The result is binding. Nobody can overrule it**, also not with a good reason. NO-GO is a valid result, and the studies of wave 1 still count.
* `input refused, nothing decided` means that no decision was made. Send the message to the group. Do not delete or change a log.
* The pilot may be repeated only for the technical reasons in section 6 of the pre-registration. Ask first.
* The pre-registration also asks for a dated "Pilot outcome" entry. Add it only after all runs on Kaku's laptop are finished, because it changes a tracked file.

## 5. Your share

These sections use the split of section 1. If the go message gives you other datasets (swap rule), replace the dataset names in all your commands, and calculate `JOBS` again (2.1). The run commands stay the same otherwise. In the wave 1 check, the long method list is for TOX_171, SMK_CAN_187, Carcinom and the TCGA datasets; the short list is for the other seven.

A run command may be started again at any time. It skips finished runs.

### 5.1 Abiy (Linux, i5-12500H, 16 threads): the slowest dataset

Your datasets: **SMK_CAN_187, CLL_SUB_111 and Prostate_GE**. `JOBS`: 15 with 16 GiB RAM, 10 with 12 GiB (section 2.1). Replace the word `JOBS` in every command.

SMK_CAN_187 is the slowest dataset of the campaign. After GO-A, its two `_soft` methods alone need about 79 CPU-hours (estimate).

**Before you start:** sections 2 and 3 are done, and the go message of section 10 is posted.

**Step 1. Open a new terminal and prepare it.** Do this in every new terminal.

```bash
cd ~/srbpso-v3
source .venv/bin/activate
mkdir -p results/logs_v3
```

**Step 2. Start wave 1 now. Do not wait for the pilot.** 540 runs, about 1 to 2 hours. The terminal shows nothing while it works. Leave it open.

```bash
systemd-inhibit --what=idle:sleep:handle-lid-switch python -u -m experiments.run --methods always --skip-unavailable --datasets SMK_CAN_187 CLL_SUB_111 Prostate_GE --jobs JOBS >> results/logs_v3/console.log 2>&1
```

**Step 3. Check wave 1** in a second terminal (prepare it as in step 1).

```bash
python -m analysis.progress --log-dir results/logs_v3 --datasets CLL_SUB_111 Prostate_GE --methods srbpso_ipk srbpso_ip srbpso_ipx srbpso_ipx_ctl
python -m analysis.progress --log-dir results/logs_v3 --datasets SMK_CAN_187 --methods srbpso random_search f500_bpso mrmr sahu2026 lasso srbpso_ipk srbpso_ip srbpso_ipx srbpso_ipx_ctl
```

Wave 1 is done when every command ends with `COMPLETE`. Expect 540 runs in total.

**Step 4. Start wave 2** when wave 1 is done **and** the pilot word is posted. Replace `GROUP` with `go_a` for GO-A, `go_b` for GO-B or `nogo` for NO-GO. All datasets run in one command.

```bash
systemd-inhibit --what=idle:sleep:handle-lid-switch python -u -m experiments.run --methods GROUP --skip-unavailable --datasets SMK_CAN_187 CLL_SUB_111 Prostate_GE --jobs JOBS >> results/logs_v3/console.log 2>&1
```

**Step 5. Check wave 2** with the commands of section 5.6. Expect 22 to 29 hours in total after GO-A, 6 to 8 after GO-B, 4 to 5 after NO-GO. After GO-A, one `_soft` run on SMK_CAN_187 can take 2 to 5 hours, and there may be long times without a new finished run. That is normal. Stopping loses the runs that are in progress.

**Step 6.** Send the logs back (section 7).

### 5.2 Yamlak (Windows 11, 12 threads): the most memory

Your dataset: **TCGA_UCEC**. It needs up to 1.2 GiB per process. Replace the word `JOBS` in every command:

| RAM shown by the check in 3.3 | `JOBS` |
|---|--:|
| 18.3 GiB or more | 11 |
| 15.7 to 18.2 GiB | 9 |
| 14.4 to 15.6 GiB | 8 |
| 11 to 14.3 GiB | 5 |
| less than 11 GiB | do not run TCGA_UCEC; swap rule 2 applies |

If the memory is full or the laptop hardly reacts, press Ctrl+C and start the same command with two jobs less.

**Before you start:** sections 2 and 3 are done, and the go message of section 10 is posted.

**Step 1. Open a new terminal and prepare it.** Do this in every new terminal.

```powershell
cd C:\srbpso-v3
$env:PATH = "C:\srbpso-v3\.venv\Scripts;$env:PATH"
$env:PYTHONUTF8 = "1"
New-Item -ItemType Directory -Force results\logs_v3 | Out-Null
```

**Step 2. Start wave 1 now. Do not wait for the pilot.** 300 runs, about 8 to 12 hours. The terminal shows nothing while it works. Leave it open.

```powershell
cmd /c "python -u -m experiments.run --methods always --skip-unavailable --datasets TCGA_UCEC --jobs JOBS >> results\logs_v3\console.log 2>&1"
```

**Step 3. Check wave 1** in a second terminal (prepare it as in step 1).

```powershell
python -m analysis.progress --log-dir results/logs_v3 --datasets TCGA_UCEC --methods srbpso random_search f500_bpso mrmr sahu2026 lasso srbpso_ipk srbpso_ip srbpso_ipx srbpso_ipx_ctl
```

Wave 1 is done when every command ends with `COMPLETE`. Expect 300 runs in total.

**Step 4. Start wave 2** when wave 1 is done **and** the pilot word is posted. Replace `GROUP` with `go_a` for GO-A, `go_b` for GO-B or `nogo` for NO-GO.

```powershell
cmd /c "python -u -m experiments.run --methods GROUP --skip-unavailable --datasets TCGA_UCEC --jobs JOBS >> results\logs_v3\console.log 2>&1"
```

**Step 5. Check wave 2** with the commands of section 5.6. Expect 11 to 17 hours in total after GO-A or GO-B. After NO-GO there is no wave 2 for TCGA_UCEC: the command finds nothing to do, and your share is done after wave 1.

**Step 6.** Send the logs back (section 7).

### 5.3 Dame (Windows 11, i7-1165G7, 8 threads, 19.7 GiB)

Your datasets: **TCGA_STAD and TOX_171**. TCGA_STAD needs up to 0.9 GiB per process. `JOBS` is the smaller of *threads minus 1* and *RAM in GiB minus 4*, rounded down (section 2.1). Examples: 8 threads with 12 or 16 GiB: 7. 12 threads with 16 GiB: 11. Replace the word `JOBS` in every command.

**With less than 11 GiB RAM, do not run TCGA_STAD.** Swap rule 3 applies: your datasets are then TOX_171, CLL_SUB_111 and Prostate_GE, with 0.5 GiB per process.

Use the PowerShell commands on Windows and the bash commands on Linux.

**Before you start:** sections 2 and 3 are done, and the go message of section 10 is posted.

**Step 1. Open a new terminal and prepare it.** Do this in every new terminal.

Windows:

```powershell
cd C:\srbpso-v3
$env:PATH = "C:\srbpso-v3\.venv\Scripts;$env:PATH"
$env:PYTHONUTF8 = "1"
New-Item -ItemType Directory -Force results\logs_v3 | Out-Null
```

Linux:

```bash
cd ~/srbpso-v3
source .venv/bin/activate
mkdir -p results/logs_v3
```

**Step 2. Start wave 1 now. Do not wait for the pilot.** 600 runs, about 8 to 11 hours. The terminal shows nothing while it works. Leave it open.

Windows:

```powershell
cmd /c "python -u -m experiments.run --methods always --skip-unavailable --datasets TCGA_STAD TOX_171 --jobs JOBS >> results\logs_v3\console.log 2>&1"
```

Linux:

```bash
systemd-inhibit --what=idle:sleep:handle-lid-switch python -u -m experiments.run --methods always --skip-unavailable --datasets TCGA_STAD TOX_171 --jobs JOBS >> results/logs_v3/console.log 2>&1
```

**Step 3. Check wave 1** in a second terminal (prepare it as in step 1).

```text
python -m analysis.progress --log-dir results/logs_v3 --datasets TCGA_STAD TOX_171 --methods srbpso random_search f500_bpso mrmr sahu2026 lasso srbpso_ipk srbpso_ip srbpso_ipx srbpso_ipx_ctl
```

Wave 1 is done when every command ends with `COMPLETE`. Expect 600 runs in total.

**Step 4. Start wave 2** when wave 1 is done **and** the pilot word is posted. Replace `GROUP` with `go_a` for GO-A, `go_b` for GO-B or `nogo` for NO-GO. Both datasets run in one command.

Windows:

```powershell
cmd /c "python -u -m experiments.run --methods GROUP --skip-unavailable --datasets TCGA_STAD TOX_171 --jobs JOBS >> results\logs_v3\console.log 2>&1"
```

Linux:

```bash
systemd-inhibit --what=idle:sleep:handle-lid-switch python -u -m experiments.run --methods GROUP --skip-unavailable --datasets TCGA_STAD TOX_171 --jobs JOBS >> results/logs_v3/console.log 2>&1
```

**Step 5. Check wave 2** with the commands of section 5.6. Expect 17 to 23 hours in total after GO-A, 14 to 18 after GO-B, 9 to 12 after NO-GO.

**Step 6.** Send the logs back (section 7).

### 5.4 Kaku (Linux, i5-1135G7, 8 threads, 15 GiB)

**First the pilot (section 4), about 10 minutes.** Then your datasets: **Carcinom and GLI_85**. Close the browser and other large programs first; they used about half of the memory when we measured.

**Before you start:** sections 2 and 3 are done, and the go message of section 10 is posted.

**Step 1. Open a new terminal and prepare it.** Do this in every new terminal.

```bash
cd ~/srbpso-v3
source .venv/bin/activate
mkdir -p results/logs_v3
```

**Step 2. Start wave 1 now. Do not wait for the pilot.** 420 runs, about 4 hours. The terminal shows nothing while it works. Leave it open.

```bash
systemd-inhibit --what=idle:sleep:handle-lid-switch python -u -m experiments.run --methods always --skip-unavailable --datasets Carcinom GLI_85 --jobs 7 >> results/logs_v3/console.log 2>&1
```

**Step 3. Check wave 1** in a second terminal (prepare it as in step 1).

```bash
python -m analysis.progress --log-dir results/logs_v3 --datasets GLI_85 --methods srbpso_ipk srbpso_ip srbpso_ipx srbpso_ipx_ctl
python -m analysis.progress --log-dir results/logs_v3 --datasets Carcinom --methods srbpso random_search f500_bpso mrmr sahu2026 lasso srbpso_ipk srbpso_ip srbpso_ipx srbpso_ipx_ctl
```

Wave 1 is done when every command ends with `COMPLETE`. Expect 420 runs in total.

**Step 4. Start wave 2** when wave 1 is done **and** the pilot word is posted. Replace `GROUP` with `go_a` for GO-A, `go_b` for GO-B or `nogo` for NO-GO. Both datasets run in one command.

```bash
systemd-inhibit --what=idle:sleep:handle-lid-switch python -u -m experiments.run --methods GROUP --skip-unavailable --datasets Carcinom GLI_85 --jobs 7 >> results/logs_v3/console.log 2>&1
```

**Step 5. Check wave 2** with the commands of section 5.6. Expect about 19 hours in total after GO-A, 9 after GO-B, 6 after NO-GO.

**Step 6.** Send the logs back (section 7).

### 5.5 Shmuye (Linux, i3-1115G4, 4 threads, 7.4 GiB)

Your datasets: **lung, ALLAML, colon and GLIOMA**. They need little memory. Never use more than 3 jobs, and use 2 if the memory is full.

**Before you start:** sections 2 and 3 are done, and the go message of section 10 is posted.

**Step 1. Open a new terminal and prepare it.** Do this in every new terminal.

```bash
cd ~/srbpso-v3
source .venv/bin/activate
mkdir -p results/logs_v3
```

**Step 2. Start wave 1 now. Do not wait for the pilot.** 480 runs, about 1 hour. The terminal shows nothing while it works. Leave it open.

```bash
systemd-inhibit --what=idle:sleep:handle-lid-switch python -u -m experiments.run --methods always --skip-unavailable --datasets lung ALLAML colon GLIOMA --jobs 3 >> results/logs_v3/console.log 2>&1
```

**Step 3. Check wave 1** in a second terminal (prepare it as in step 1).

```bash
python -m analysis.progress --log-dir results/logs_v3 --datasets lung ALLAML colon GLIOMA --methods srbpso_ipk srbpso_ip srbpso_ipx srbpso_ipx_ctl
```

Wave 1 is done when every command ends with `COMPLETE`. Expect 480 runs in total.

**Step 4. Start wave 2** when wave 1 is done **and** the pilot word is posted. Replace `GROUP` with `go_a` for GO-A, `go_b` for GO-B or `nogo` for NO-GO. All datasets run in one command.

```bash
systemd-inhibit --what=idle:sleep:handle-lid-switch python -u -m experiments.run --methods GROUP --skip-unavailable --datasets lung ALLAML colon GLIOMA --jobs 3 >> results/logs_v3/console.log 2>&1
```

**Step 5. Check wave 2** with the commands of section 5.6. Expect about 21 hours in total after GO-A, 15 after GO-B, 3 after NO-GO.

**Step 6.** Send the logs back (section 7).

### 5.6 Check wave 2 (everyone)

First run your wave 1 check again. Then run the lines for the posted word. Replace `MICRO` with your microarray datasets and `TCGA` with your TCGA datasets. Leave out a line if you have none. The commands are the same on Linux and Windows.

GO-A:

```text
python -m analysis.progress --log-dir results/logs_v3 --datasets MICRO --methods srbpso_v3a "srbpso_v3a_K*" random_search_v3 f500_bpso_v3 sahu2026_v3
python -m analysis.progress --log-dir results/logs_v3 --datasets TCGA --methods srbpso_v3a random_search_v3 f500_bpso_v3 sahu2026_v3
```

GO-B:

```text
python -m analysis.progress --log-dir results/logs_v3 --datasets MICRO --methods srbpso_v3b "srbpso_v3b_K*" random_search_v3 f500_bpso_v3 sahu2026_v3
python -m analysis.progress --log-dir results/logs_v3 --datasets TCGA --methods srbpso_v3b random_search_v3 f500_bpso_v3 sahu2026_v3
```

NO-GO (TCGA has no wave 2):

```text
python -m analysis.progress --log-dir results/logs_v3 --datasets MICRO --methods "srbpso_ipk_K*"
```

**Your share is done only when every command ends with `COMPLETE`.** Expected new runs per dataset: GO-A and GO-B 420 (microarray) or 120 (TCGA); NO-GO 300 (microarray).

The groups `always`, `go_a`, `go_b` and `nogo` in the progress tool also count the five methods of section 9. They say `INCOMPLETE` until the second round is finished.

## 6. If something goes wrong

**The safe answer is almost always: run the same command again.** Finished runs are kept, and a damaged log is made again.

To see problems without seeing scores:

```bash
grep -E 'FAILED|STOPPED|NOT RUN|refused|Error' results/logs_v3/console.log
```

```powershell
Select-String -Path results\logs_v3\console.log -Pattern "FAILED|STOPPED|NOT RUN|refused|Error"
```

The console log keeps old messages. Whether a problem still exists is decided by the progress tool.

| Symptom | Cause | What to do |
|---|---|---|
| The command stopped; the laptop slept, restarted or crashed; the window was closed; Ctrl+C | Interrupted | Run the same command again. Only runs in progress are lost. |
| `FAILED <dataset> <method> run N` | One run failed; the others went on | Run the same command again. If the same run fails twice, stop and ask. |
| `FAILED ... worker process was killed ... out of memory?`, or the laptop hardly reacts | Not enough memory | Press Ctrl+C, close other programs, and run the same command with a smaller `--jobs` (two less). |
| `a campaign group needs committed code, but uncommitted changes in ...` | A tracked file was changed, or a new source file exists | Run `git status --short` and `git diff --stat`. **Stop and ask** before you undo anything. |
| `the commit cannot be read` | git is missing, or the folder is not a clone | Install git, or make a new clone (section 3). A downloaded ZIP of the project does not work. |
| `other library versions than requirements.txt` | Wrong environment | Activate `.venv` (step 1 of your section). If it stays: `python -m pip install -r requirements.txt`. |
| `existing logs do not belong to this command; nothing was run or changed` | Stale logs with other settings, or from changed code | **Stop and ask.** Do not move or delete the files. Send the message. |
| `STOPPED: HEAD moved ...` or `STOPPED: source files changed` | Someone pulled, committed or edited during a run | `git rev-parse HEAD` must show the commit of the go message, and `git status --short` no source file. If both are right, run the same command again. If not, stop and ask. |
| `FAILED dataset ...` with `could not download` | Network problem | Run `python -m common.data` until it prints 12 `ok` lines. It continues where it stopped. Then run the same command again. |
| `SHA-256 is ..., expected ...` | The data file is damaged or not the registered one | Move that one file out of `data/raw/` and run `python -m common.data`. If it happens again, stop and ask. |
| `these methods of the group have no module` | `--skip-unavailable` is missing | Add it. If you have the second-round code, stop and ask instead: all modules should be there. |
| `systemd-inhibit` reports an error | Your Linux does not allow it | Leave out `systemd-inhibit --what=...` and switch off sleep in the system settings. |
| `NOT RUN, module missing: ...` | The five methods of section 9 | Expected in the first round. In the second round, stop and ask. |
| `corrupt` in the progress tool | A damaged log | Run the same run command again; it replaces the file. If it stays corrupt, stop and ask. |
| The run command is gone, but old Python processes still hold memory | The main process was killed by force; its workers stayed | Restart the laptop, then run the same command again. |
| No new finished run for a long time | Slow methods: `_soft` arms, or Lasso on Carcinom and TCGA | Check that the CPU is busy. If it is, wait. If the CPU is idle for 10 minutes, press Ctrl+C and run the same command again. |
| Much slower than the table (more than 1.5 times) | Battery, power mode, heat, other programs, or a wrong estimate | Check the first four. Do not stop running. Tell the group early, so that a dataset that **nobody has started** can move. |

**Stop and ask in the group chat** if: the same error comes twice; a message is not in this table; a fix would need a change of code, settings, logs or commit; or you are not sure. Waiting costs hours. A wrong fix can cost the whole campaign.

## 7. Sending the results back

Do this only when your share is done **and no run command is working**. A commit moves HEAD, and that would stop a run.

**With write access to the project: one branch per member.** Replace `NAME` with your first name in small letters. Name your own dataset folders, one by one.

```text
git switch -c logs-v3-NAME
git add results/logs_v3/DATASET1 results/logs_v3/DATASET2
git status --short
git commit -m "campaign v3 logs: DATASET1, DATASET2 (runs 1-30)"
git push -u origin logs-v3-NAME
```

* `git status --short` must show only new files (`A`) in your own dataset folders. If it shows `M` or `D`, do not commit; ask.
* Kaku also adds `results/logs_v3_pilot` and `results/tables_v3_pilot`.
* Do not add `console.log`. Everyone has a file with that name, so it would cause a conflict. Keep it on your laptop until the collector says that all is well.
* Never pull, merge, rebase or force-push this branch. Do not push to `main` or `revision-v3`.
* If you must run something again after the commit, that is allowed. The new commit only adds logs.

**Without write access: a zip.** Send it to Kaku.

```bash
zip -r logs_v3_NAME.zip results/logs_v3 -x '*.log' '*.tmp'
```

```powershell
Compress-Archive -Path results\logs_v3\* -DestinationPath logs_v3_NAME.zip
```

**The collector (Kaku) checks** for every delivery, before anything is analysed:

1. The branch changes only the member's dataset folders: `git diff --stat revision-v3...origin/logs-v3-NAME`.
2. It is merged with a normal merge commit. **No squash and no rebase**, because every log names its commit.
3. The progress commands of 5.1–5.6 end with `COMPLETE` on the merged folder.
4. The logs can be traced to committed code and the registered settings and data. This prints commits and library versions, no scores:

```text
python -c "import sys; from analysis.campaign import load_campaign; load_campaign(['results/logs_v3'], [(sys.argv[1], m) for m in sys.argv[2:]])" DATASET METHOD1 METHOD2
```

5. No dataset comes from two laptops.
6. The old results are unchanged: `bash tools/check_v2_frozen.sh` prints nothing. This needs the tag `campaign-v2-final`, which exists on Kaku's laptop.

Members keep their folder until the collector has confirmed all checks.

## 8. Rules for an assistant

If an assistant runs this for you, it must follow this section. It must also follow sections 2.2 and 6.

**Read in this order:** this file; `RUN_STATUS_v3.tmp` in the project folder, if it exists; sections 1–6, 11 and 12 of `PREREGISTRATION_v3.md`; the output of `python -m experiments.run --help` and `python -m analysis.progress --help`.

**First, ask the student:** which member they are, whether the go message is posted and with which commit, and which datasets the go message gives them. Do not guess these.

**It may do alone:**

* the laptop check, the checks in 3.3, the tests and the run-99 trial;
* reading code and documents;
* the progress commands and the problem search of section 6, as often as needed (every 30 minutes is enough);
* writing `RUN_STATUS_v3.tmp`;
* starting the **same** run command again after an interruption, if the commit is right and no other run command is working.

**It needs the student's approval for:**

* installing software, and changing power or update settings;
* the first start of wave 1, wave 2 or the pilot, and the gate command;
* a different `--jobs` number;
* moving a data file, every commit and push, and every message to other people.

**It must never:**

* change source files, `configs/`, `requirements.txt`, tests, or the pre-registration, also not to repair an error;
* delete, move, rename or edit a log, or use `--overwrite` or `--allow-dirty`;
* write to `results/logs/`, `results/logs_v2/` or another old result;
* open or print the console log or the run logs, or report a score. `acc=` lines must not appear in its messages. The run-99 trial is the only exception;
* choose or question the pilot decision, or start wave 2 without the posted word;
* pull, merge, rebase, reset, stash, clean, or switch branches while a run command works;
* start two run commands at the same time;
* say that a run, dataset or wave is finished unless the progress tool ended with **exit code 0** for it. A finished run command is not enough. Show the last line of the progress tool as evidence.

**How to run long commands.** The command takes hours, longer than many tools allow. Give the command to the student for their own terminal window, or start it in a way that survives the end of the session. Before every start, check that none is working:

```bash
pgrep -af experiments.run
```

```powershell
Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object CommandLine -like "*experiments.run*" | Select-Object ProcessId, CommandLine
```

**Exit codes.** Progress tool: 0 complete, 1 incomplete, 2 wrong call. Runner: 0 everything ran, 1 something failed, was refused or was not started. Gate script: 0 with a decision, 2 without one. In PowerShell the code is in `$LASTEXITCODE`, in bash in `$?`. Read it directly after the command, not after a pipe.

**Status table.** Keep it in `RUN_STATUS_v3.tmp`. git ignores this name, so it does not block a run. Update it after every step, so that a new session can continue. On a new session, check the table against the progress tool; the tool is right.

```text
member:            datasets (go message):          jobs:
go-message commit:                       git rev-parse HEAD:
pilot word (GO-A/GO-B/NO-GO, as posted):

| Step                   | Status (todo/running/done) | Started | Last check | Progress tool, last line | Exit code |
|------------------------|----------------------------|---------|------------|--------------------------|-----------|
| 2.1 laptop check       |                            |         |            | -                        | -         |
| 3.3 checks and tests   |                            |         |            | -                        |           |
| 3.4 trial, speed score |                            |         |            |                          |           |
| 4 pilot (Kaku only)    |                            |         |            |                          |           |
| wave 1, <dataset>      |                            |         |            |                          |           |
| wave 2, <dataset>      |                            |         |            |                          |           |
| 7 logs sent            |                            |         |            | -                        | -         |

Exact run command in use:
Problems, and what was done:
Questions for the group:
```

## 9. The second round: five more methods

The five remaining pre-registered methods now exist: `svm_rfe`, `stability_selection` and `rf_importance` (Study 3b), `masa_pso` and `en_nsga2` (Study 5). Each runs 30 times on every dataset: 5 x 12 x 30 = **1,800 runs**. Everyone keeps the same datasets, laptop and `JOBS` as in the first round.

**Before you start**

* Your first round is `COMPLETE`, no run is working, and Kaku has confirmed that your files arrived. Changing the branch stops a working run.
* Kaku has posted the second go message with the full commit.
* The code is on its own branch, `revision-v3-round2`. Do not pull `revision-v3`.
* **Do not use the group words `always` or `nogo` here.** If you committed your first-round logs, they leave your folder when you change the branch, and these words would then repeat finished runs. The commands below name only the five new methods.

**Step 1. Get the new code.** Prepare the terminal as in step 1 of your part of section 5, then:

```text
git fetch origin
git switch revision-v3-round2
git rev-parse HEAD
git status --short
```

`git rev-parse HEAD` must print the posted commit. If you did not commit your first-round logs, `git status --short` lists them with `??`. That is fine. Then create the log folder if it is gone: `mkdir -p results/logs_v3` (Linux) or `New-Item -ItemType Directory -Force results\logs_v3 | Out-Null` (Windows).

**Step 2. Check** (about 2 minutes). The first command must print `360 of 360 files are correct`. MASA-PSO reads these stored gene rankings; do not compute them again.

```text
python tools/make_mic_ranks.py --datasets v3 --runs 1-30 --check
python -m tests.test_v3_selectors
python -m tests.test_v3_en_nsga2
python -m tests.test_v3_masa_pso
python -u -m experiments.run --methods svm_rfe stability_selection rf_importance masa_pso en_nsga2 --config configs/v3.json --datasets colon --runs 99 --jobs 2 --log-dir ../srbpso-trial/round2
```

Every test line must start with `ok` (or `skipped`), and the trial must finish five runs. These methods have not been run on Windows before. If something fails, stop and send the complete output (section 3.5).

**Step 3. Run.** Replace `DATASETS` with your datasets, separated by spaces, and `JOBS` with your number.

Linux:

```bash
systemd-inhibit --what=idle:sleep:handle-lid-switch python -u -m experiments.run --methods svm_rfe stability_selection rf_importance masa_pso en_nsga2 --config configs/v3.json --datasets DATASETS --jobs JOBS >> results/logs_v3/console.log 2>&1
```

Windows:

```powershell
cmd /c "python -u -m experiments.run --methods svm_rfe stability_selection rf_importance masa_pso en_nsga2 --config configs/v3.json --datasets DATASETS --jobs JOBS >> results\logs_v3\console.log 2>&1"
```

If it stops, start the same command again. It continues where it stopped.

**Step 4. Check progress**, at any time, in a second terminal:

```text
python -m analysis.progress --log-dir results/logs_v3 --datasets DATASETS --methods svm_rfe stability_selection rf_importance masa_pso en_nsga2
```

Expected: 150 runs per dataset, so Abiy 450, Yamlak 150, Dame 300, Kaku 300, Shmuye 600, and then `COMPLETE`.

**Step 5. Send the logs** as a zip (section 7).

**Time.** Stability selection takes most of it. Rough estimates from single measurements: about 3 hours for Kaku and 7 to 8 for Yamlak. The others were not measured.

## 10. Settle this before the first counted run

Nobody starts the pilot or wave 1 before both points are done. The setup and the run-99 trial may be done earlier.

- [ ] **All five authors agree to the pre-registration.** Signature lines are filled in and committed before the go message, or after all runs. Not in between.
- [ ] **Any rewrite of the git history is finished.** Every log names its commit. If the history is rewritten later, that commit disappears and the analysis refuses the logs. After the go message, nobody rewrites history or force-pushes.

Then:

1. Kaku pushes the branch `revision-v3` (it was not on GitHub when this guide was written) and posts its full commit.
2. All five members do the setup and the speed test, and post CPU, RAM and score.
3. The group applies the swap rule of section 1, once.
4. Kaku posts the go message:

```text
GO: campaign v3, branch revision-v3, commit <full hash>.
Swap rule lines used: <none, 1, 2, 3>.
Abiy: <datasets>
Yamlak: <datasets>
Dame: <datasets>
Kaku: <datasets>
Shmuye: <datasets>
```

If you cloned before the go message: `git pull` once, before your first run, and check the commit again.

## 11. Where the hours come from

**Measured** on Kaku's laptop (i5-1135G7) with run 99 and 3 processes at a time. Seconds per run, all 5 folds:

| Method | TOX_171 | SMK_CAN_187 | Carcinom | lung | CLL_SUB_111 | TCGA_STAD | TCGA_UCEC |
|---|--:|--:|--:|--:|--:|--:|--:|
| `srbpso_v3a` | 52 | 90 | 70 | 62 | 37 | 289 | 522 |
| `srbpso_ipk` | 19 | 43 | 27 | 13 | 14 | 202 | 204 |
| `srbpso` | – | 39 | – | 36 | 26 | – | 204 |
| `srbpso_ip` | – | 92 | – | – | – | – | – |
| `f500_bpso_v3` | – | 145 | 170 | – | – | – | 708 |
| `lasso` | 371 | 319 | 1,568 | – | – | – | over 2,279, stopped |
| `srbpso_v3a_K20u` | 69 | 93 | – | – | 50 | – | – |
| `srbpso_v3a_K20u_soft` | – | over 926, stopped | over 775, stopped | – | – | – | – |
| Peak memory per process, MiB | 267 | 600 | 332 | 231 | 302 | 874 | 1,185 |

Memory is the highest value seen for the measured methods. Stopped runs count with the memory they had reached.

**Speed of a laptop at full load** = jobs ÷ slowdown. The slowdown is the time per run in the v2 logs at full load, divided by the time per run above (`srbpso`):

| Laptop | Jobs in v2 | Slowdown | Speed |
|---|--:|---|--:|
| Kaku | 7 | 46 s / 26 s = 1.8 (CLL_SUB_111), 49 / 36 = 1.4 (lung); 1.6 used | 7 / 1.6 = 4.4 |
| Shmuye | 3 | 1.3 to 1.45 (colon, ALLAML, Prostate_GE); 1.4 used | 3 / 1.4 = 2.1 |
| Yamlak | 11 | 109 s / 31 s = 3.6 (GLI_85); Lasso 403 / 128 = 3.1; 3.35 used | 11 / 3.35 = 3.3 |
| Abiy | – | not measured | 6 (assumption; the long times use 4.5) |
| Dame, i7-1165G7 | – | not measured | 4 (assumption; the long times use 3) |

For Yamlak the long times use 3.3 and the short times 5, in case the laptop is faster than in the v2 logs.

**Hours** = seconds per run × 30 runs, summed over the methods, ÷ 3600 = CPU-hours. CPU-hours ÷ speed = hours.

| Dataset | CPU-hours, wave 1 | Total if GO-A | Total if GO-B | Total if NO-GO |
|---|--:|--:|--:|--:|
| colon | 0.2 | 6 | 6 | 1 |
| ALLAML | 0.4 | 9 | 6 | 2 |
| GLIOMA | 0.3 | 6 | 6 | 1 |
| lung | 1.0 | 24 | 14 | 4 |
| Prostate_GE | 0.4 | 13 | 7 | 2 |
| GLI_85 | 1.1 | 27 | 9 | 5 |
| CLL_SUB_111 | 0.8 | 21 | 8 | 3 |
| TOX_171 | 5 | 31 | 16 | 8 |
| SMK_CAN_187 | 6 | 96 | 21 | 16 |
| Carcinom | 16 | 56 | 29 | 21 |
| TCGA_STAD | 28 | 39 | 38 | 28 |
| TCGA_UCEC | 39 | 56 | 55 | 39 |
| **All** | **99** | **382** | **217** | **130** |

All values in this table are **estimates**. The largest uncertainties:

* **`_soft` after GO-A.** We assume that the time grows with samples² × genes. From GLI_85 (1,090 s) this gives 52 s for colon; measured were 55 s. For SMK_CAN_187 it gives 1,090 × (187² × 19,993) / (85² × 22,283) ≈ 4,700 s per run. Two methods × 30 runs × 4,700 s = 79 CPU-hours.
* **Lasso on TCGA.** The time grows with samples × genes × classes (one model per class): about 90 s per million, from TOX_171, SMK_CAN_187 and Carcinom. For TCGA_UCEC: 507 × 15,500 × 4 ≈ 31 million, so about 2,800 s per run.
* **Methods without a measurement** use the nearest measured method or dataset.
* **Speeds** come from smaller datasets. Large datasets may slow a full laptop down more.
