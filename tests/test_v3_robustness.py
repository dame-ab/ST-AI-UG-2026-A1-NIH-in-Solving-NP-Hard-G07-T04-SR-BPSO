"""Provenance, stale logs, crashed workers and machine details of campaign v3 (offline, synthetic data).
Run:  python -m tests.test_v3_robustness"""
from __future__ import annotations

import contextlib
import copy
import getpass
import io
import json
import os
import platform
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import experiments.run as runner
from analysis import campaign, progress, reclassify
from analysis.campaign import CampaignError, check_provenance
from analysis.logs import load_logs
from analysis.machines import MachineMap
from common import provenance
from common.config import RESULTS_DIR, ROOT, load_config
from common.pool import run_all
from common.provenance import GitState, git_state
from experiments.methods import METHODS, campaign_methods, config_problem, get

V3 = ROOT / "configs" / "v3.json"
CLEAN = GitState("a" * 40, ())
DIRTY = GitState("a" * 40, ("srbpso/engine.py",))
NO_GIT = GitState(None, None)


# ---- helpers ------------------------------------------------------------------------------------
@contextlib.contextmanager
def _tmp():
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


def _git(root, *args) -> str:
    cmd = ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false", *args]
    return subprocess.run(cmd, cwd=root, check=True, capture_output=True, text=True).stdout.strip()


@contextlib.contextmanager
def _repo():
    """A small repository with one source file and one committed result."""
    with _tmp() as root:
        _git(root, "init", "-q")
        for name in ("srbpso/a.py", "results/logs_v3/x/m/run_01.json", "notes.md"):
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text("1\n")
        _git(root, "add", "-A")
        _git(root, "commit", "-qm", "one")
        yield root


class _Data:
    def __init__(self, name="toy"):
        rng = np.random.default_rng(0)
        self.y = np.repeat([0, 1, 2], 20)
        self.X = rng.normal(size=(60, 60))
        self.X[:, 0] += 2 * self.y
        self.C, self.N, self.name, self.sha256, self.low_expression_filter = 3, 60, name, "0" * 64, False


def _run(*args, state=CLEAN, states=None, libraries=(), load=_Data) -> tuple[int | str, str]:
    """(exit status or message, everything printed) of the runner on synthetic data."""
    out = io.StringIO()
    seq = iter(states) if states else None
    fake_state = (lambda *a: next(seq)) if seq else (lambda *a: state)
    with mock.patch.object(runner, "load_dataset", load), mock.patch.object(runner, "_dataset", _Data), \
            mock.patch.object(runner, "git_state", fake_state), \
            mock.patch.object(runner, "library_mismatches", lambda: list(libraries)), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            code = runner.main([str(a) for a in args])
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue()


def _args(tmp, methods=("srbpso_ipk",), runs="99", *extra):
    cfg = load_config(V3)
    cfg["swarm"].update(P=8, T=2)
    path = tmp / "cfg.json"
    path.write_text(json.dumps(cfg))
    return ["--config", path, "--methods", *methods, "--datasets", "colon", "--runs", runs, "--jobs", "1",
            "--log-dir", tmp / "logs", *extra]


def _logs(tmp):
    return {p.parent.name + "/" + p.stem: json.loads(p.read_text()) for p in (tmp / "logs").rglob("run_*.json")}


# ---- 1. git state -------------------------------------------------------------------------------
def test_dirty_is_source_code_and_never_new_results():
    with _repo() as root:
        head = _git(root, "rev-parse", "HEAD")
        assert git_state(root) == GitState(head, ())
        (root / "results/logs_v3/x/m/run_02.json").write_text("{}")          # untracked result
        (root / "scratch.txt").write_text("x")                               # untracked, not a source file
        assert git_state(root).clean
        _git(root, "add", "results")                                         # staged result
        assert git_state(root).clean
        (root / "srbpso/new.py").write_text("x")                             # untracked source
        assert git_state(root).dirty == ("srbpso/new.py",)
        (root / "srbpso/new.py").unlink()
        (root / "numpy.py").write_text("x")                                  # would shadow a library
        assert git_state(root).dirty == ("numpy.py",)
        (root / "numpy.py").unlink()
        (root / "configs").mkdir()
        (root / "configs/other file.json").write_text("{}")
        assert git_state(root).dirty == ("configs/other file.json",)
        (root / "configs/other file.json").unlink()
        (root / "notes.md").write_text("changed")                            # any modified tracked file
        assert git_state(root).dirty == ("notes.md",)
    with _tmp() as nowhere:
        assert git_state(nowhere) == NO_GIT and not NO_GIT.clean


def test_groups_need_a_clean_commit_and_pinned_libraries():
    with _tmp() as tmp:
        for state, text in ((DIRTY, "srbpso/engine.py"), (NO_GIT, "git")):
            for group in ("pilot", "pilot_v2ref"):
                for extra in ((), ("--allow-dirty",)):
                    code, _ = _run("--methods", group, "--log-dir", tmp / "x", *extra, state=state)
                    assert isinstance(code, str) and text in code, (group, code)
        code, _ = _run("--methods", "pilot", "--log-dir", tmp / "x", libraries=["numpy is 1.0, pinned 2.0"])
        assert "numpy is 1.0" in code
        assert not (tmp / "x").exists()


def test_named_methods_on_a_dirty_tree():
    with _tmp() as tmp:
        code, _ = _run(*_args(tmp, runs="98,99"), state=DIRTY)
        assert isinstance(code, str) and "--allow-dirty" in code and not _logs(tmp)
        assert _run(*_args(tmp), state=DIRTY)[0] == 0                        # run 99 only
        assert _run(*_args(tmp, runs="98,99"), "--allow-dirty", state=DIRTY)[0] == 0
        env = {k: v["environment"] for k, v in _logs(tmp).items()}
        assert env["srbpso_ipk/run_99"]["git_dirty"] is True
        assert env["srbpso_ipk/run_99"]["git_dirty_allowed"] == "run 99"
        assert env["srbpso_ipk/run_98"]["git_dirty_allowed"] == "--allow-dirty"
        assert env["srbpso_ipk/run_98"]["git_commit"] == "a" * 40


def test_state_is_read_once_and_logged_in_every_worker():
    with _tmp() as tmp:
        assert _run(*_args(tmp, runs="97,98"))[0] == 0
        assert all(log["environment"]["git_dirty"] is False and log["environment"]["git_commit"] == "a" * 40
                   for log in _logs(tmp).values())
    assert "git_state" not in runner.run_task.__code__.co_names


def test_a_new_head_or_changed_source_stops_scheduling():
    moved = GitState("b" * 40, ())
    changed = GitState("a" * 40, ("srbpso/engine.py",))
    for later, text in ((moved, "HEAD"), (changed, "srbpso/engine.py")):
        with _tmp() as tmp:
            code, out = _run(*_args(tmp, runs="96,97,98"), states=[CLEAN, CLEAN, later, later, later])
            assert code == 1 and text in out and "2 task(s) not started" in out, out
            assert list(_logs(tmp)) == ["srbpso_ipk/run_96"]
    with _tmp() as tmp:                                                      # an edited note stops nothing
        note = GitState("a" * 40, ("TEAM_RUNS.md",))
        assert _run(*_args(tmp, runs="97,98"), states=[CLEAN] + [note] * 9)[0] == 0


# ---- 1. analysis --------------------------------------------------------------------------------
def _v3_log(commit, method="srbpso_ipk", **env):
    cfg = load_config(V3)
    return {"dataset": "colon", "method": method, "run": 1, "folds": [{"fold": 1}],
            "kwargs": get(method).kwargs, "config": cfg,
            "effective_config": json.loads(json.dumps(get(method).effective_config(cfg))),
            "environment": {"git_commit": commit, "git_dirty": False, "numpy": "2.5.4", "scipy": "1", "sklearn": "2",
                            **env}}


def _refusal(log) -> str:
    try:
        check_provenance({("colon", log["method"]): {1: log}})
    except CampaignError as exc:
        return str(exc)
    return ""


def test_analysis_refuses_logs_without_a_usable_commit():
    head = _git(ROOT, "rev-parse", "HEAD")
    prereg = provenance.preregistration_commit()
    assert prereg == _git(ROOT, "log", "--diff-filter=A", "--format=%H", "--", "PREREGISTRATION_v3.md")
    lines = check_provenance({("colon", "srbpso_ipk"): {1: _v3_log(head), 2: _v3_log(prereg)}})
    assert any(head in x and "2.5.4" in x for x in lines) and any(prereg in x for x in lines)
    assert "uncommitted" in _refusal(_v3_log(head, git_dirty=True))
    assert "uncommitted" in _refusal(_v3_log(head, git_dirty=None))
    assert "no commit" in _refusal(_v3_log(None))
    assert "no commit" in _refusal(_v3_log("--all"))
    assert "fetch" in _refusal(_v3_log("0123456789" * 4))                    # not in this clone
    assert "pre-registration" in _refusal(_v3_log(_git(ROOT, "rev-parse", prereg + "~1")))


def test_frozen_v2_logs_still_load():
    pairs = [("colon", m) for m in ("srbpso", "mrmr", "lasso")]
    logs = campaign.load_campaign([RESULTS_DIR / "logs_v2"], pairs)
    assert {len(runs) for runs in logs.values()} == {30}


# ---- 2. stale logs ------------------------------------------------------------------------------
def test_config_problem():
    cfg, log = load_config(V3), _v3_log("a" * 40)
    assert config_problem(log, cfg) is None
    other = copy.deepcopy(log)
    other["effective_config"]["srbpso"]["K_max"] = 49
    assert "srbpso.K_max" in config_problem(other, cfg)
    assert "kwargs" in config_problem({**log, "kwargs": {"repair": False}}, cfg)
    assert "effective_config" in config_problem({k: v for k, v in log.items() if k != "effective_config"}, cfg)
    assert "not registered" in config_problem({**log, "method": "nope"}, cfg)
    note = copy.deepcopy(log)
    note["effective_config"]["_comment"] = "reworded"
    assert config_problem(note, cfg) is None


def test_runner_refuses_a_stale_log_and_keeps_it():
    with _tmp() as tmp:
        assert _run(*_args(tmp))[0] == 0
        path = runner.log_path("colon", "srbpso_ipk", 99, tmp / "logs")
        log = json.loads(path.read_text())
        log["effective_config"]["fitness"]["alpha"] = 0.5
        path.write_text(json.dumps(log))
        before = path.read_bytes()
        for extra in ((), ("--overwrite",)):
            code, _ = _run(*_args(tmp), *extra)
            assert isinstance(code, str) and "fitness.alpha" in code and "run_99.json" in code
        assert path.read_bytes() == before


def test_groups_refuse_an_existing_log_from_a_dirty_tree():
    with _tmp() as tmp:
        for state, bad in ((CLEAN, False), (DIRTY, True)):
            path = tmp / str(bad) / "colon" / "mrmr" / "run_31.json"
            path.parent.mkdir(parents=True)
            env = {"git_commit": state.commit, "git_dirty": not state.clean}
            path.write_text(json.dumps({**_v3_log("a" * 40, "mrmr"), "environment": env}))
            real = runner.select_methods
            with mock.patch.object(runner, "select_methods", lambda *a, **k: [m for m in real(*a, **k) if m == "mrmr"]):
                code, out = _run("--methods", "pilot", "--datasets", "colon", "--runs", "31", "--log-dir",
                                 tmp / str(bad), "--jobs", "1")
            assert ("uncommitted" in str(code)) if bad else (code == 0 and "0 task" in out), (code, out)


def test_a_log_cut_after_a_brace_is_run_again():
    with _tmp() as tmp:
        assert _run(*_args(tmp))[0] == 0
        path = runner.log_path("colon", "srbpso_ipk", 99, tmp / "logs")
        text = path.read_text()
        path.write_text(text[: text.index("}") + 1])
        assert _run(*_args(tmp))[0] == 0 and json.loads(path.read_text())["run"] == 99


def test_analysis_refuses_a_stale_log():
    log = _v3_log(_git(ROOT, "rev-parse", "HEAD"))
    log["effective_config"]["srbpso"]["prior_scope"] = "outer_train"
    assert "srbpso.prior_scope" in _refusal(log)


def test_library_pins():
    with _tmp() as tmp:
        req = tmp / "r.txt"
        req.write_text(f"numpy=={np.__version__}\n# note\n\nscipy==0.0.1\nno-such-package==1.0\n")
        found = provenance.library_mismatches(req)
        assert len(found) == 2 and "scipy" in found[0] and "0.0.1" in found[0] and "not installed" in found[1]
    assert provenance.library_mismatches() == []


# ---- 3. run 99 ----------------------------------------------------------------------------------
def test_run_99_never_lands_in_results():
    base = ["--methods", "srbpso_ipk", "--config", V3, "--datasets", "colon", "--jobs", "1"]
    with _tmp() as tmp:
        for runs, folder in (("99", ()), ("1-2,99", ()), ("99", ("--log-dir", RESULTS_DIR / "logs_v3")),
                             ("99", ("--log-dir", RESULTS_DIR / "logs_v2" / ".." / "logs_v3" / "sub")),
                             ("98-100", ("--log-dir", RESULTS_DIR / "logs_v3_pilot" / "v3"))):
            code, _ = _run(*base, "--runs", runs, *folder)
            assert isinstance(code, str) and "run 99" in code and "--log-dir" in code, (runs, folder, code)
        assert not (RESULTS_DIR / "logs_v3").exists() or not list((RESULTS_DIR / "logs_v3").rglob("run_99.json"))
        assert _run(*_args(tmp))[0] == 0


# ---- 4. failing tasks and killed workers --------------------------------------------------------
def _task(folder: str, name: str, action: str) -> str:
    """Leave a trace in ``folder``, then finish, fail or die like a process killed by the system."""
    Path(folder, f"{name}.{time.time_ns()}").touch()
    if action == "die" or (action == "die once" and len(list(Path(folder).glob(f"{name}.*"))) == 1):
        if sys.platform == "win32":
            os._exit(9)
        os.kill(os.getpid(), signal.SIGKILL)
    if action == "fail":
        raise MemoryError("too large")
    time.sleep(0.05)
    return f"done {name}"


def _pool(actions, jobs, stop=lambda: None):
    with _tmp() as tmp, contextlib.redirect_stdout(io.StringIO()) as out, \
            contextlib.redirect_stderr(io.StringIO()) as err:
        tasks = [(str(tmp), f"t{i}", a) for i, a in enumerate(actions)]
        result = run_all(_task, tasks, jobs, lambda t: t[1], stop)
        return result, sorted(out.getvalue().split()[1::2]), err.getvalue()


def test_a_killed_worker_costs_only_its_own_task():
    for jobs in (2, 3):
        result, done, err = _pool(["ok", "die", "ok", "ok", "fail", "ok", "die", "ok"], jobs)
        assert done == ["t0", "t2", "t3", "t5", "t7"], (done, err)
        assert sorted(n for n, _ in result.failures) == ["t1", "t4", "t6"]
        assert result.not_started == 0 and "killed" in dict(result.failures)["t1"]
        result, done, _ = _pool(["die once", "ok", "ok"], jobs)              # killed by chance: made again
        assert done == ["t0", "t1", "t2"] and not result.failures


def test_runner_survives_a_real_kill_of_its_worker():
    """The command line with two workers on colon (run 99): one worker is killed from outside."""
    with _tmp() as tmp:
        cmd = [sys.executable, "-u", "-m", "experiments.run", "--config", str(V3), "--methods", "srbpso_ipk",
               "srbpso_ip", "--datasets", "colon", "--runs", "99", "--jobs", "2", "--log-dir", str(tmp / "logs")]
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        killed = _kill_a_busy_descendant(proc.pid)
        out = proc.communicate(timeout=300)[0]
        assert killed and proc.returncode == 0 and "2 task(s) to run" in out, out
        assert sorted(_logs(tmp)) == ["srbpso_ip/run_99", "srbpso_ipk/run_99"]


def _kill_a_busy_descendant(root: int) -> bool:
    """SIGKILL the first worker below ``root`` that has used 0.5 s of CPU time (Linux)."""
    if not Path("/proc/self/stat").exists():
        raise unittest.SkipTest("needs /proc")
    for _ in range(600):
        parent, cpu = {}, {}
        for stat in Path("/proc").glob("[0-9]*/stat"):
            try:
                fields = stat.read_text().rsplit(")", 1)[1].split()
            except OSError:
                continue
            pid = int(stat.parent.name)
            parent[pid], cpu[pid] = int(fields[1]), int(fields[11]) / os.sysconf("SC_CLK_TCK")
        for pid in parent:
            up = pid
            while up in parent and up != root:
                up = parent[up]
            if up == root and pid != root and cpu[pid] > 0.5:
                os.kill(pid, signal.SIGKILL)
                return True
        time.sleep(0.05)
    return False


def test_one_job_continues_after_a_failure():
    result, done, err = _pool(["ok", "fail", "ok"], 1)
    assert done == ["t0", "t2"] and [n for n, _ in result.failures] == ["t1"] and "too large" in err


def test_stop_finishes_what_is_running():
    left = iter([None, None, None] + ["changed"] * 9)
    result, done, _ = _pool(["ok"] * 8, 2, lambda: next(left))
    assert result.stopped == "changed" and len(done) == 3 and result.not_started == 5


def test_runner_lists_failures_at_the_end_and_goes_on():
    real = runner.run_fold

    def broken(method, *a, **k):
        if method == "srbpso_ip":
            raise ValueError("broken arm")
        return real(method, *a, **k)
    with _tmp() as tmp, mock.patch.object(runner, "run_fold", broken):
        code, out = _run(*_args(tmp, ("srbpso_ip", "srbpso_ipk")))
        assert code == 1 and list(_logs(tmp)) == ["srbpso_ipk/run_99"]
        assert "broken arm" in out.splitlines()[-1] and "srbpso_ip run 99" in out.splitlines()[-1]


def test_a_dataset_that_cannot_be_loaded_fails_only_its_own_tasks():
    def load(name):
        if name == "lung":
            raise ConnectionError("no network")
        return _Data(name)
    with _tmp() as tmp:
        args = _args(tmp)
        args[args.index("colon")] = "lung"
        args.insert(args.index("lung") + 1, "colon")
        code, out = _run(*args, load=load)
        assert code == 1 and "no network" in out and list(_logs(tmp)) == ["srbpso_ipk/run_99"]


# ---- 5. reclassify ------------------------------------------------------------------------------
def test_reclassify_loads_every_dataset_first_in_the_parent():
    seen = []

    def load(name):
        seen.append(name)
        if name == "lung":
            raise ConnectionError("no network")
    tasks = [({"dataset": d, "method": "m", "run": q}, ["rf"], Path("x")) for d in ("colon", "lung") for q in (1, 2)]
    ran = []

    def fake(fn, tasks_, *a, **k):
        assert seen == ["colon", "lung"]
        ran.extend(tasks_)
        return mock.Mock(failures=[], stopped=None, not_started=0)
    with mock.patch.object(reclassify, "load_dataset", load), mock.patch.object(reclassify, "run_all", fake), \
            contextlib.redirect_stderr(io.StringIO()) as err:
        assert reclassify._execute(tasks, 2) == 2
    assert [t[0]["dataset"] for t in ran] == ["colon", "colon"] and "no network" in err.getvalue()


# ---- 6. machine ---------------------------------------------------------------------------------
def test_hardware_names_the_cpu_and_nothing_personal():
    hw = provenance.hardware()
    assert set(hw) == {"cpu_model", "ram_gib"} and hw["cpu_model"] and 0.5 < hw["ram_gib"] < 4096
    text = json.dumps(runner._environment(CLEAN, None)).lower()
    for secret in (platform.node(), getpass.getuser(), str(Path.home())):
        assert len(secret) < 3 or secret.lower() not in text
    assert '"serial' not in text and '"host' not in text


def test_cpu_model_parsing():
    linux = "processor\t: 0\nmodel name\t: 11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz\nserial\t: 77\n"
    assert provenance.parse_cpuinfo(linux) == "11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz"
    assert provenance.parse_cpuinfo("processor : 0\n") is None
    with mock.patch.dict(os.environ, PROCESSOR_IDENTIFIER="Intel64 Family 6"), \
            mock.patch.dict(sys.modules, winreg=None), mock.patch.object(provenance.sys, "platform", "win32"):
        assert provenance.cpu_model() == "Intel64 Family 6"


def test_machine_groups_with_and_without_a_cpu_model():
    v2 = {"environment": {"cpu_count": 8, "platform": "Linux-6"}}
    new = {"environment": {"cpu_count": 8, "platform": "Linux-6", "cpu_model": "Intel Core i5-1135G7 @ 2.40GHz"}}
    other = {"environment": {"cpu_count": 8, "platform": "Linux-6", "cpu_model": "AMD Ryzen 3"}}
    plain, shipped = MachineMap(), MachineMap.read(ROOT / "analysis" / "machines.json")
    assert plain.identify(v2) == "8 CPUs, Linux"
    assert len({plain.identify(x) for x in (v2, new, other)}) == 3           # never guessed
    assert shipped.identify(v2) == shipped.identify(new) == "i5-1135G7" != shipped.identify(other)
    windows = {"environment": {"cpu_count": 12, "platform": "Windows-11", "cpu_model": "Some CPU"}}
    assert shipped.identify(windows) == "windows-12-thread"
    labelled = {"environment": {**new["environment"], "machine_label": "kaku"}}
    assert shipped.identify(labelled) == "kaku"


# ---- missing plug-in modules --------------------------------------------------------------------
def test_missing_modules_are_named_refused_and_never_forgotten():
    saved = dict(METHODS)
    try:
        for name in ("masa_pso", "en_nsga2", "svm_rfe", "stability_selection", "rf_importance"):
            METHODS.pop(name, None)
        assert {"masa_pso", "en_nsga2"} <= set(campaign_methods("always", "colon"))
        with _tmp() as tmp:
            args = ["--methods", "always", "--datasets", "colon", "--runs", "98", "--log-dir", tmp / "logs",
                    "--jobs", "1"]
            code, _ = _run(*args)
            assert "masa_pso" in code and "svm_rfe" in code and "--skip-unavailable" in code
            seen = []
            with mock.patch.object(runner, "run_all", lambda fn, tasks, *a, **k: seen.extend(t[1] for t in tasks)
                                   or mock.Mock(failures=[], stopped=None, not_started=0)):
                code, out = _run(*args, "--skip-unavailable")
            assert code == 0 and "masa_pso" in out.splitlines()[-1]
            assert set(seen) == {"srbpso_ipk", "srbpso_ip", "srbpso_ipx", "srbpso_ipx_ctl"}
            (tmp / "logs").mkdir(exist_ok=True)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = progress.main(["--log-dir", str(tmp / "logs"), "--datasets", "colon", "--methods", "always",
                                      "--runs", "98"])
            assert code == 1 and "0/9 runs finished" in buf.getvalue() and "masa_pso" in buf.getvalue()
    finally:
        METHODS.clear()
        METHODS.update(saved)


def test_logs_written_by_the_runner_pass_the_loader():
    with _tmp() as tmp:
        assert _run(*_args(tmp))[0] == 0
        log = load_logs(tmp / "logs")[("colon", "srbpso_ipk")][99]
        assert log["environment"]["cpu_model"] and log["environment"]["ram_gib"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
            except unittest.SkipTest as exc:
                print("skipped", name, exc)
                continue
            print("ok", name)
