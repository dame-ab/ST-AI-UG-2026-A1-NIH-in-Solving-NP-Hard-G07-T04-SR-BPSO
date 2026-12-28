"""Offline tests of the pre-registered pilot gate G1 (analysis/g1_gate.py) on synthetic run logs.
Run:  python -m tests.test_g1_gate"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import tempfile
from pathlib import Path

import numpy as np

from analysis.g1_gate import DATASETS, RUNS, V2_METHOD, VERSIONS, GateInputError, evaluate, main, passes

N_PER_CLASS = 100                 # synthetic test fold: 100 samples per class, so BA moves in steps of 0.005
K_OUT = 5
SIZES = {"colon": 62, "GLI_85": 85}


def _fold(f: int, errors: int, inner: float, is_v3: bool, time_s: float) -> dict:
    """One fold record with ``errors`` of 200 test samples wrong, i.e. BA = 1 - errors / 200."""
    y = [0] * N_PER_CLASS + [1] * N_PER_CLASS
    pred = [1] * errors + y[errors:]
    rec = {"fold": f, "test_bacc": 1.0 - errors / (2 * N_PER_CLASS), "y_test": y, "y_pred": pred, "time_s": time_s}
    # v3 logs a Brier score as inner_cv_error; the gate must not use it
    return {**rec, "inner_cv_error": 0.777, "inner_bal_error": inner} if is_v3 else {**rec, "inner_cv_error": inner}


def _log(dataset: str, method: str, q: int, errors: int, inner: float, time_s: float = 1.0) -> dict:
    is_v3 = method in VERSIONS
    return {"dataset": dataset, "method": method, "run": q, "K_out": K_OUT, "dataset_sha256": f"sha-{dataset}",
            "folds": [_fold(f, errors, inner, is_v3, time_s) for f in range(1, K_OUT + 1)],
            "config": {"campaign": "v3" if is_v3 else "v2"}}


def _write(root: Path, log: dict, name: str | None = None) -> Path:
    p = root / log["dataset"] / log["method"] / (name or f"run_{log['run']:02d}.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(log), encoding="utf-8")
    return p


# (test errors of 200, inner error). v2: BA 0.80, gap 0.20. GOOD: BA 0.85, gap 0.05. BAD: as v2.
V2, GOOD, BAD = (40, 0.0), (30, 0.10), (40, 0.0)


@contextlib.contextmanager
def _pilot(a=GOOD, b=GOOD, v2=V2):
    """Complete pilot in a temporary folder; each argument is one (errors, inner) pair or {dataset: pair}."""
    with tempfile.TemporaryDirectory() as tmp:
        v3_dir, v2_dir = Path(tmp) / "v3", Path(tmp) / "v2ref"
        for d in DATASETS:
            for method, spec in ((VERSIONS[0], a), (VERSIONS[1], b), (V2_METHOD, v2)):
                errors, inner = spec[d] if isinstance(spec, dict) else spec
                root = v2_dir if method == V2_METHOD else v3_dir
                for q in RUNS:
                    _write(root, _log(d, method, q, errors, inner, time_s=1.0 if method == V2_METHOD else 3.0))
        yield v3_dir, v2_dir


def _decision(**kw) -> str:
    with _pilot(**kw) as (v3, v2):
        return evaluate(v3, v2)["decision"]


def _refuses(v3: Path, v2: Path, text: str) -> None:
    """The gate stops with an error naming ``text``, prints no decision and writes no result file."""
    out, err, target = io.StringIO(), io.StringIO(), v3.parent / "g1.json"
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(["--v3-dir", str(v3), "--v2-dir", str(v2), "--out", str(target)])
    assert code == 2 and not target.exists()
    assert "GO" not in out.getvalue(), out.getvalue()
    assert text in err.getvalue(), err.getvalue()


# ---- the three decisions ------------------------------------------------------------------------
def test_go_a_when_only_a_or_both_pass():
    assert _decision(a=GOOD, b=BAD) == "GO-A"
    assert _decision(a=GOOD, b=GOOD) == "GO-A"
    assert _decision(a=GOOD, b=(10, 0.05)) == "GO-A"          # a better v3-B does not change the choice


def test_go_b_when_only_b_passes():
    assert _decision(a=BAD, b=GOOD) == "GO-B"


def test_no_go_when_neither_passes():
    assert _decision(a=BAD, b=BAD) == "NO-GO"


# ---- criteria and thresholds ------------------------------------------------------------------
def test_gap_must_shrink_on_both_datasets():
    one = {"colon": GOOD, "GLI_85": (30, 0.0)}                # GLI_85: gap 0.15 > 0.6 * 0.20
    assert _decision(a=one, b=BAD) == "NO-GO"


def test_gap_threshold_is_inclusive():
    # v2 gap 0.20, so the limit is 0.12; BA 0.85 gives a gap of 0.15 - inner
    assert _decision(a=(30, 0.03), b=BAD) == "GO-A"
    assert _decision(a=(30, 0.03 - 1e-6), b=BAD) == "NO-GO"


def test_ba_gain_is_averaged_and_threshold_is_inclusive():
    # +0.05 and -0.01 average to exactly 0.02
    assert _decision(a={"colon": (30, 0.10), "GLI_85": (42, 0.15)}, b=BAD) == "GO-A"
    assert _decision(a={"colon": (31, 0.10), "GLI_85": (42, 0.15)}, b=BAD) == "NO-GO"
    assert _decision(a=(36, 0.10), b=BAD) == "GO-A"           # +0.02 on both
    assert _decision(a=(37, 0.15), b=BAD) == "NO-GO"          # small gap, gain only 0.015


def test_rounding_to_10_decimals():
    ok = {"colon": 0.2, "GLI_85": 0.2}
    assert passes({d: 0.12 + 4e-11 for d in ok}, ok, {d: 0.02 - 4e-11 for d in ok})["passed"]
    assert not passes({d: 0.12 + 1e-9 for d in ok}, ok, {d: 0.05 for d in ok})["passed"]
    assert not passes({d: 0.0 for d in ok}, ok, {d: 0.02 - 1e-9 for d in ok})["passed"]


def test_non_positive_v2_gap_fails_criterion_1():
    good = {"colon": GOOD, "GLI_85": (30, 0.50)}              # gap well below any limit
    for inner in (0.20, 0.30):                                # v2 gap 0 and -0.10 on GLI_85
        assert _decision(a=good, b=good, v2={"colon": V2, "GLI_85": (40, inner)}) == "NO-GO"


def test_gap_uses_inner_bal_error_and_means_over_runs():
    with _pilot() as (v3, v2):
        r = evaluate(v3, v2)
        for d in DATASETS:
            assert np.isclose(r["methods"][V2_METHOD][d]["gap"], 0.20)
            assert np.isclose(r["methods"]["srbpso_v3a"][d]["gap"], 0.05)      # not based on 0.777
            assert np.isclose(r["methods"]["srbpso_v3a"][d]["bacc"], 0.85)
            assert np.isclose(r["versions"]["srbpso_v3a"]["time_ratio"][d], 3.0)
        _write(v3, _log("colon", "srbpso_v3a", 31, errors=40, inner=0.10))     # one run: gap 0.10, BA 0.80
        r = evaluate(v3, v2)
        assert np.isclose(r["methods"]["srbpso_v3a"]["colon"]["gap"], (0.10 + 4 * 0.05) / 5)
        assert np.isclose(r["methods"]["srbpso_v3a"]["colon"]["bacc"], (0.80 + 4 * 0.85) / 5)


# ---- incomplete or wrong input is refused ------------------------------------------------------
def test_refuses_missing_run_method_or_folder():
    with _pilot() as (v3, v2):
        (v3 / "GLI_85" / "srbpso_v3b" / "run_33.json").unlink()   # v3-A alone would give GO-A
        _refuses(v3, v2, "missing [33]")
    with _pilot() as (v3, v2):
        (v2 / "colon" / "srbpso" / "run_35.json").unlink()
        _refuses(v3, v2, "missing [35]")
    with _pilot() as (v3, v2):
        _refuses(v3, v2 / "nothing_here", "does not exist")


def test_refuses_wrong_run_numbers():
    for q in (30, 36, 99):
        with _pilot() as (v3, v2):
            _write(v3, _log("colon", "srbpso_v3a", q, *GOOD))
            _refuses(v3, v2, f"unexpected [{q}]")


def test_refuses_duplicate_or_misfiled_run():
    with _pilot() as (v3, v2):
        _write(v3, _log("colon", "srbpso_v3a", 32, *GOOD), name="run_032.json")
        _refuses(v3, v2, "duplicate")
    with _pilot() as (v3, v2):                                    # run 32 stored in the file of run 33
        _write(v3, _log("colon", "srbpso_v3a", 32, *GOOD), name="run_33.json")
        _refuses(v3, v2, "run_33.json")


def _edited(edit) -> dict:
    log = copy.deepcopy(_log("colon", "srbpso_v3a", 31, *GOOD))
    edit(log)
    return log


def test_refuses_damaged_log():
    cases = {
        "folds": lambda g: g["folds"].pop(),
        "duplicate fold": lambda g: g["folds"].__setitem__(1, copy.deepcopy(g["folds"][0])),
        "inner_bal_error": lambda g: g["folds"][0].pop("inner_bal_error"),
        "test_bacc": lambda g: g["folds"][0].__setitem__("test_bacc", 0.99),
        "time_s": lambda g: g["folds"][0].__setitem__("time_s", float("nan")),
        "campaign": lambda g: g["config"].__setitem__("campaign", "v2"),
        "y_test": lambda g: g["folds"][0].update(y_test=[1] * 100 + [0] * 100,
                                                 y_pred=[0] * 30 + [1] * 70 + [0] * 100),
        "dataset_sha256": lambda g: g.__setitem__("dataset_sha256", "other"),
    }
    for text, edit in cases.items():
        with _pilot() as (v3, v2):
            _write(v3, _edited(edit))
            _refuses(v3, v2, text.split()[-1])
    with _pilot() as (v3, v2):
        (v3 / "colon" / "srbpso_v3a" / "run_31.json").write_text("{", encoding="utf-8")
        _refuses(v3, v2, "run_31.json")


def test_other_methods_are_ignored():
    with _pilot() as (v3, v2):
        for root in (v3, v2):                                     # mRMR is the isolation check of the pilot
            _write(root, {**_log("colon", "srbpso", 1, 0, 0.0), "method": "mrmr"})
        assert evaluate(v3, v2)["decision"] == "GO-A"


# ---- command line --------------------------------------------------------------------------------
def test_command_line_prints_one_decision_and_writes_it():
    with _pilot(a=BAD) as (v3, v2):
        out, target = io.StringIO(), v3.parent / "tables" / "g1.json"
        args = ["--v3-dir", str(v3), "--v2-dir", str(v2), "--out", str(target)]
        with contextlib.redirect_stdout(out):
            assert main(args) == 0
        assert out.getvalue().splitlines()[-1] == "GO-B"
        assert json.loads(target.read_text(encoding="utf-8"))["decision"] == "GO-B"
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            assert main(args) == 2                                # an existing result is never overwritten


def test_evaluate_raises_gate_input_error():
    with _pilot() as (v3, v2):
        (v3 / "colon" / "srbpso_v3a" / "run_31.json").unlink()
        try:
            evaluate(v3, v2)
        except GateInputError:
            return
    raise AssertionError("incomplete input was accepted")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
