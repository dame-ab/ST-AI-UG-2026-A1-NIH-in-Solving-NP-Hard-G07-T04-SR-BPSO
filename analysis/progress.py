"""How far is a campaign folder? Finished and expected runs per method, and the files to look at.

A run counts as finished only if its log can be read, belongs to its folder and holds every outer fold with
its balanced accuracy and gene panel. Exit status: 0 = complete, 1 = incomplete, 2 = wrong call.
Nothing is written or deleted. To repair a corrupt log, delete that file and start the same run command.

    python -m analysis.progress --log-dir results/logs_v3 --datasets TOX_171 --methods always
    python -m analysis.progress --log-dir results/logs_v3 --datasets colon lung --methods 'srbpso_ipk*' mrmr

--methods takes method names, name patterns with *, registry groups (main, ablation, sparsity, exp), all (every
v2 method) and the campaign groups of experiments/methods.py (pilot, pilot_v2ref, always, go_a, go_b, nogo).
"""
from __future__ import annotations

import argparse
import sys
from fnmatch import fnmatchcase
from pathlib import Path

from analysis.campaign import log_problems
from analysis.logs import LogError, read_log
from experiments.methods import CAMPAIGN_GROUPS, METHODS, campaign_methods, group_key
from experiments.run import _parse_runs, log_path

REGISTRY_GROUPS = ("main", "ablation", "sparsity", "exp")


def expected_methods(words: list[str], dataset: str) -> list[str]:
    """Method names selected by ``words`` on one dataset, without duplicates.

    Raises:
        KeyError: if a word selects nothing.
    """
    names: list[str] = []
    for word in words:
        if word in REGISTRY_GROUPS:
            found = [m for m, spec in METHODS.items() if spec.group == word]
        elif word == "all":
            found = [m for m, spec in METHODS.items() if spec.group != "exp"]
        elif group_key(word) in CAMPAIGN_GROUPS:
            found = campaign_methods(group_key(word), dataset)
        else:
            found = [m for m in METHODS if fnmatchcase(m, word)]
        if not found:
            raise KeyError(f"{word!r} is not a method, pattern or group of experiments/methods.py")
        names += found
    return list(dict.fromkeys(names))


def check_run(path: Path, run: int) -> str | None:
    """None if the log is complete, otherwise what is wrong with it."""
    try:
        log = read_log(path)
    except LogError as exc:
        return str(exc).removeprefix(f"{path}: ")
    if log["run"] != run:
        return f"the log says run {log['run']}"
    problems = log_problems(log)
    return "; ".join(problems[:3]) if problems else None


def check_method(log_dir: Path, dataset: str, method: str, runs: list[int]) -> tuple[list[Path], dict[Path, str]]:
    """(missing files, {corrupt file: reason}) of one method on one dataset."""
    missing, corrupt = [], {}
    for q in runs:
        path = log_path(dataset, method, q, log_dir)
        if not path.exists():
            missing.append(path)
            continue
        problem = check_run(path, q)
        if problem:
            corrupt[path] = problem
    return missing, corrupt


def main(argv=None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log-dir", required=True, type=Path)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--runs", default=None, help="e.g. 1-30 or 1,2,5 (default 1-30; pilot groups 31-35)")
    args = ap.parse_args(argv)
    preset = next((CAMPAIGN_GROUPS[group_key(w)] for w in args.methods if group_key(w) in CAMPAIGN_GROUPS), {})
    try:
        runs = _parse_runs(args.runs or preset.get("runs", "1-30"))
        plan = {d: expected_methods(args.methods, d) for d in args.datasets}
    except (KeyError, ValueError) as exc:
        print(f"progress: {exc.args[0]}", file=sys.stderr)
        return 2
    done = 0
    problems: list[str] = []
    for d, methods in plan.items():
        print(d)
        for m in methods:
            missing, corrupt = check_method(args.log_dir, d, m, runs)
            finished = len(runs) - len(missing) - len(corrupt)
            done += finished
            print(f"  {m:28s} {finished}/{len(runs)}" + ("" if finished == len(runs) else "  <-- incomplete"))
            problems += [f"missing  {p}" for p in missing] + [f"corrupt  {p}: {why}" for p, why in corrupt.items()]
    expected = len(runs) * sum(map(len, plan.values()))
    print(*problems, sep="\n", end="\n" if problems else "")
    print(f"{done}/{expected} runs finished: {'COMPLETE' if done == expected else 'INCOMPLETE'}")
    return 0 if done == expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
