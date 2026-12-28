"""Offline tests of tools/check_g1_independent.py, the second implementation of pilot gate G1
(PREREGISTRATION_v3.md, sections 6 and 11), on synthetic logs in temporary folders.
Run:  env/bin/python -m tests.test_g1_independent"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "tools" / "check_g1_independent.py"
RUNS = range(31, 36)
SHA = {"colon": "ffcdeba03eb67cec403fa1dc9f827c22a6e2c57786bf3e01dfe1b4b3e25e0a2f",
       "GLI_85": "c1170b0b7ef8dc8e5d4982deb179da81035c766a5c2b74aff55270d65007b57a"}
CLASS_SIZES = {"colon": (40, 22), "GLI_85": (26, 59)}
V2, A, B = "srbpso", "srbpso_v3a", "srbpso_v3b"
DECISIONS = ("GO-A", "GO-B", "NO-GO")

# (method, dataset) -> (wrong class-0 predictions over the 25 folds, gap). On colon every fold has 8 test
# samples of class 0, so one error less raises the dataset BA by 1 / (8 * 2 * 25) = 0.0025.
PASS_BOTH = {(V2, "colon"): (100, 0.20), (V2, "GLI_85"): (50, 0.15),
             (A, "colon"): (80, 0.10), (A, "GLI_85"): (50, 0.05),
             (B, "colon"): (80, 0.10), (B, "GLI_85"): (50, 0.05)}


# ---- synthetic logs -----------------------------------------------------------------------------
def make_log(method, dataset, run, n_errors, gap):
    """One log whose method has ``n_errors`` errors in 5 runs and exactly the wanted mean gap."""
    n0, n1 = CLASS_SIZES[dataset]
    sizes = [(len(range(f, n0, 5)), len(range(f, n1, 5))) for f in range(5)]
    per_fold = [n_errors // 25 + (i < n_errors % 25) for i in range(25)]
    mean_error = sum(e / sizes[i % 5][0] / 2 for i, e in enumerate(per_fold)) / 25
    inner_key = "inner_cv_error" if method == V2 else "inner_bal_error"
    folds = []
    for f, (a, b) in enumerate(sizes):
        wrong = per_fold[(run - 31) * 5 + f]
        folds.append({"fold": f + 1, "n_test": a + b, "time_s": 2.0 if method == V2 else 6.0,
                      "test_bacc": ((a - wrong) / a + 1.0) / 2,
                      "y_test": [0] * a + [1] * b, "y_pred": [1] * wrong + [0] * (a - wrong) + [1] * b,
                      inner_key: mean_error - gap})
    return {"dataset": dataset, "dataset_sha256": SHA[dataset], "method": method, "run": run, "K_out": 5,
            "summary": {"test_bacc": sum(x["test_bacc"] for x in folds) / 5}, "folds": folds,
            "config": {"campaign": "v2" if method == V2 else "v3"}}


def path_of(root, method, dataset, run):
    return Path(root) / ("v2" if method == V2 else "v3") / dataset / method / f"run_{run:02d}.json"


def write_pilot(root, spec):
    for (method, dataset), (n_errors, gap) in spec.items():
        for run in RUNS:
            path = path_of(root, method, dataset, run)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(make_log(method, dataset, run, n_errors, gap)))


def call(root, *extra):
    return subprocess.run([sys.executable, str(SCRIPT), "--v3-dir", f"{root}/v3", "--v2-dir", f"{root}/v2",
                           *extra], capture_output=True, text=True)


def decide(changes=None):
    with tempfile.TemporaryDirectory() as root:
        write_pilot(root, {**PASS_BOTH, **(changes or {})})
        res = call(root)
    assert res.returncode == 0, res.stderr
    return res.stdout.strip().splitlines()[-1]


def assert_refused(res):
    assert res.returncode == 2, (res.returncode, res.stdout, res.stderr)
    assert res.stderr.strip() and "Traceback" not in res.stderr
    assert not any(d in res.stdout for d in DECISIONS)


def refused_after(damage):
    """Write a valid pilot, apply ``damage(root)`` and require a refusal."""
    with tempfile.TemporaryDirectory() as root:
        write_pilot(root, PASS_BOTH)
        damage(root)
        assert_refused(call(root))


def edit(change, method=A, dataset="colon", run=33):
    """A damage function that rewrites one log."""
    def damage(root):
        path = path_of(root, method, dataset, run)
        log = json.loads(path.read_text())
        change(log)
        path.write_text(json.dumps(log))
    return damage


# ---- decisions ----------------------------------------------------------------------------------
def test_go_a_has_priority():
    assert decide() == "GO-A"
    assert decide({(B, "colon"): (100, 0.19)}) == "GO-A"


def test_go_b():
    assert decide({(A, "colon"): (80, 0.13)}) == "GO-B"                  # gap of A too large on colon
    assert decide({(A, "GLI_85"): (50, 0.10)}) == "GO-B"                 # ... on GLI_85 only
    assert decide({(A, "colon"): (100, 0.10)}) == "GO-B"                 # BA of A did not improve


def test_no_go():
    assert decide({(A, "colon"): (100, 0.10), (B, "GLI_85"): (50, 0.10)}) == "NO-GO"


def test_gap_threshold_after_rounding():
    fail_b = {(B, "colon"): (100, 0.10)}
    assert decide({**fail_b, (A, "colon"): (80, 0.12)}) == "GO-A"        # exactly 0.60 * 0.20
    assert decide({**fail_b, (A, "colon"): (80, 0.12 + 4e-11)}) == "GO-A"
    assert decide({**fail_b, (A, "colon"): (80, 0.12 + 2e-10)}) == "NO-GO"


def test_ba_threshold_after_rounding():
    fail_b = {(B, "colon"): (100, 0.10)}
    assert decide({**fail_b, (A, "colon"): (84, 0.10)}) == "GO-A"        # (16 * 0.0025 + 0) / 2 = 0.02
    assert decide({**fail_b, (A, "colon"): (85, 0.10)}) == "NO-GO"


def test_v2_gap_must_be_positive():
    for gap in (0.0, 4e-11, -0.05):
        assert decide({(V2, "GLI_85"): (50, gap), (A, "GLI_85"): (50, -0.2),
                       (B, "GLI_85"): (50, -0.2)}) == "NO-GO", gap


# ---- refusals -----------------------------------------------------------------------------------
def test_missing_run_or_folder():
    for method in (V2, A, B):
        refused_after(lambda root, m=method: path_of(root, m, "GLI_85", 35).unlink())
    refused_after(lambda root: (Path(root) / "v2").rename(Path(root) / "other"))


def test_duplicate_run():
    def copy(root):
        path = path_of(root, A, "colon", 31)
        path.with_name("run_31_copy.json").write_text(path.read_text())
    refused_after(copy)
    refused_after(edit(lambda log: log.update(run=32)))                  # run 32 twice, run 33 missing


def test_wrong_runs():
    for method, run in ((A, 30), (B, 36), (V2, 1)):
        def extra(root, m=method, q=run):
            log = {**make_log(m, "colon", 31, *PASS_BOTH[(m, "colon")]), "run": q}
            path_of(root, m, "colon", q).write_text(json.dumps(log))
        refused_after(extra)


def test_tampered_test_bacc():
    for method in (V2, A, B):
        refused_after(edit(lambda log: log["folds"][2].update(test_bacc=0.99), method=method))
    refused_after(edit(lambda log: log["summary"].update(test_bacc=0.99)))


def test_bad_folds_and_values():
    def fold(**kw):
        return edit(lambda log: log["folds"][0].update(kw))
    refused_after(edit(lambda log: log["folds"].pop()))
    refused_after(fold(fold=2))
    refused_after(edit(lambda log: log["folds"][0].pop("inner_bal_error")))
    refused_after(edit(lambda log: log["folds"][0].pop("inner_cv_error"), method=V2))
    for bad in (float("nan"), float("inf"), None, "0.1", True, -0.1, 1.1):
        refused_after(fold(inner_bal_error=bad))
    refused_after(fold(test_bacc=float("nan")))
    refused_after(fold(y_pred=[0]))
    refused_after(fold(y_test=[], y_pred=[]))
    refused_after(lambda root: path_of(root, B, "colon", 34).write_text("{"))


def test_wrong_configuration_or_identity():
    refused_after(edit(lambda log: log["config"].update(campaign="v2")))
    refused_after(edit(lambda log: log["config"].update(campaign="v3"), method=V2))
    refused_after(edit(lambda log: log["config"].update(swarm={"P": 10})))
    refused_after(edit(lambda log: log.update(effective_config={"fitness": {"alpha": 0.99}})))
    refused_after(edit(lambda log: log.update(method=B)))
    refused_after(edit(lambda log: log.update(dataset="GLI_85")))
    refused_after(edit(lambda log: log.update(environment={"git_dirty": True})))


def test_other_data_or_test_folds():
    refused_after(edit(lambda log: log.update(dataset_sha256="0" * 64)))

    def reorder(log):
        for key in ("y_test", "y_pred"):                                 # same BA, other patient order
            log["folds"][0][key].reverse()
    refused_after(edit(reorder))


# ---- comparison with the first script -----------------------------------------------------------
def test_g1_json():
    with tempfile.TemporaryDirectory() as root:
        write_pilot(root, PASS_BOTH)
        other = Path(root) / "g1.json"
        for text, code in (('{"decision": "GO-A"}', 0), ('{"decision": "NO-GO"}', 1)):
            other.write_text(text)
            res = call(root, "--g1-json", str(other))
            assert res.returncode == code, res.stderr
            assert ("DISAGREE" in res.stdout) == (code == 1)
            assert res.stdout.strip().splitlines()[-1] == "GO-A"         # its own decision, always
        for text in ("{", "[]", "{}", '{"decision": "yes"}'):
            other.write_text(text)
            assert_refused(call(root, "--g1-json", str(other)))
        assert_refused(call(root, "--g1-json", f"{root}/absent.json"))


def test_writes_no_files():
    with tempfile.TemporaryDirectory() as root:
        write_pilot(root, PASS_BOTH)
        before = {p: p.read_bytes() for p in Path(root).rglob("*") if p.is_file()}
        call(root)
        assert before == {p: p.read_bytes() for p in Path(root).rglob("*") if p.is_file()}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
