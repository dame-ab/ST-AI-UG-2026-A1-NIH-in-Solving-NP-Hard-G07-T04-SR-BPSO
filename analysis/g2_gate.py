"""Confirmatory gate G2 (PREREGISTRATION_v3.md, section 6): P, Q or F.

REF (``srbpso_v3a`` after GO-A, ``srbpso_v3b`` after GO-B, ``srbpso_ipk`` after NO-GO) is compared with
mRMR, Lasso and the published swarm method on the ten microarray datasets, runs 1-30. BA, stability,
panel size and BA non-inferiority are four Holm families of three exact Wilcoxon tests. The last line
printed is the outcome alone.

Missing, duplicate, damaged or inconsistent runs stop the script with exit status 2; nothing is decided
or written. Only when a run cannot be repaired by rerunning it with the same seed, --accept-missing
REASON applies the missing-data rule of section 7: the affected tests are n/a, count as not significant
and enter Holm with p = 1. The reason and the missing runs are part of the result.

    python -m analysis.g2_gate --log-dir results/logs_v3 results/logs_v2 \\
        --g1-json results/tables_v3_pilot/g1.json --out results/tables_v3/g2.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from analysis.campaign import CampaignError, Values, load_campaign, missing_runs
from analysis.output import OutputError, safe_out_dir
from analysis.prereg import G2_FAMILIES, MICROARRAY, REF_OF, families, g2_outcome, log_methods, run_family


def read_pilot_decision(path: str | Path) -> str:
    """The decision in the file written by ``analysis.g1_gate``."""
    try:
        decision = json.loads(Path(path).read_text(encoding="utf-8"))["decision"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise CampaignError(f"{path}: no pilot decision ({exc!r})") from exc
    if decision not in REF_OF:
        raise CampaignError(f"{path}: {decision!r} is not one of {sorted(REF_OF)}")
    return decision


def describe_missing(missing: dict) -> list[str]:
    """One line per dataset and method with missing runs."""
    return [f"{d}/{m}: missing runs {', '.join(map(str, runs))}" for (d, m), runs in missing.items()]


def check_complete(logs: dict, pairs, accept_missing: str | None) -> dict | None:
    """Refuse missing runs, or return the record of the accepted ones (None if nothing is missing)."""
    missing = describe_missing(missing_runs(logs, pairs))
    if missing and not accept_missing:
        raise CampaignError("incomplete data:\n  " + "\n  ".join(missing))
    return {"reason": accept_missing, "missing": missing} if missing else None


def needed_pairs(tests, ref: str, datasets) -> set[tuple[str, str]]:
    """(dataset, method) of every log that ``tests`` need."""
    return {(d, m) for t in tests for row in (t.first, t.second) for m in log_methods(row, ref) for d in datasets}


def evaluate(log_dirs, decision: str, accept_missing: str | None = None) -> dict:
    """Read the logs, compute the four families and return the outcome with every number.

    Raises:
        CampaignError: if the logs are damaged, inconsistent or (without ``accept_missing``) incomplete.
    """
    ref = REF_OF[decision]
    fam = {name: families(decision)[name] for name in G2_FAMILIES}
    pairs = needed_pairs([t for tests in fam.values() for t in tests], ref, MICROARRAY)
    logs = load_campaign(log_dirs, pairs)
    accepted = check_complete(logs, pairs, accept_missing)
    values = Values(logs, MICROARRAY, ref)
    results = {name: run_family(tests, values, MICROARRAY) for name, tests in fam.items()}
    return {**g2_outcome(results, decision), "ref": ref, "datasets": list(MICROARRAY), "accepted_missing": accepted,
            "tests": [r for rows in results.values() for r in rows]}


def format_test(r: dict) -> str:
    """One readable line of a test result."""
    head = f"{r['family']:22s} {r['first']} vs {r['second']} ({r['metric']}):"
    if r["p"] is None:
        return f"{head} {r['status']}"
    if r["margin"] is None:
        verdict = f"significantly {r['direction']}" if r["significant"] else "not significant"
    else:
        verdict = "non-inferior" if r["significant"] else "non-inferiority not shown"
    return (f"{head} mean difference {r['mean_difference']:+.4f}, W+ {r['w_plus']:g}, W- {r['w_minus']:g}, "
            f"zeros {r['n_zero']}, p {r['p']:.5f}, Holm p {r['p_holm']:.5f}: {verdict}")


def report(result: dict) -> str:
    """Readable summary; the last line is the outcome alone."""
    lines = [f"pilot decision {result['pilot_decision']}, REF = {result['ref']}, n = {len(result['datasets'])}"]
    if result["accepted_missing"]:
        lines.append(f"ACCEPTED MISSING RUNS ({result['accepted_missing']['reason']}): "
                     + "; ".join(result["accepted_missing"]["missing"]))
    lines += [format_test(r) for r in result["tests"]]
    lines += [f"{name}: {'yes' if ok else 'no'}" for name, ok in result["checks"].items()]
    return "\n".join([*lines, result["outcome"]])


def main(argv=None) -> int:
    """Command-line entry point; 0 with an outcome, 2 (and no outcome) if the input is refused."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log-dir", nargs="+", required=True, help="log folders, read together (v3 and reused v2 logs)")
    ap.add_argument("--g1-json", required=True, type=Path, help="result file of analysis.g1_gate")
    ap.add_argument("--accept-missing", metavar="REASON", default=None,
                    help="apply the missing-data rule to runs that cannot be repaired")
    ap.add_argument("--out", type=Path, default=None, help="JSON file for the numbers and the outcome")
    args = ap.parse_args(argv)
    try:
        if args.out is not None:
            safe_out_dir(args.out.parent, args.log_dir)
            if args.out.exists():
                raise CampaignError(f"{args.out} already exists and is not overwritten")
        result = evaluate(args.log_dir, read_pilot_decision(args.g1_json), args.accept_missing)
    except (CampaignError, OutputError) as exc:
        print(f"g2_gate: input refused, nothing decided: {exc}", file=sys.stderr)
        return 2
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
