"""Every pre-registered test of campaign v3 in one report (PREREGISTRATION_v3.md, sections 6-9).

Sections: g2, study2, study3a, study3b, study4, mutation, study5 (across-dataset tests on the ten
microarray datasets, one Holm family each), descriptive (REF in the 13 fixed rows: Friedman with Holm
against REF, Nadeau-Bengio, Cliff's delta; no decision uses them) and rnaseq (means per TCGA cohort, no
test). The per-dataset Wilcoxon tables come from analysis/stats.py. Runs that are missing or damaged stop
the script (exit status 2, nothing written); see analysis/g2_gate.py for --accept-missing.

Files in --out-dir (which must not hold an earlier report):
    tests.csv                every test: mean difference, W+, W-, zeros, p, Holm p, direction, status
    differences.csv          the difference of every test on every dataset
    sensitivity.csv          G2 without colon and GLI_85 (n = 8); it never changes the outcome
    new_dataset_means.csv    means over the three new datasets, without a test
    dataset_means.csv        BA, stability and size per dataset (and BA with SVM / RF if given)
    arms.csv                 panels above K, repair activity and consensus fallbacks
    friedman_v3.csv, descriptive.csv
    claims.json, stats_v3_summary.md

    python -m analysis.confirmatory --log-dir results/logs_v3 results/logs_v2 --g1-json <g1.json> \\
        --reclass-dir results/reclassified_v3 --out-dir results/tables_v3/confirmatory
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from analysis.campaign import CampaignError, Values, load_campaign
from analysis.g2_gate import check_complete, format_test, needed_pairs, read_pilot_decision
from analysis.inference import cliffs_delta, friedman_vs_control, nadeau_bengio
from analysis.logs import matched_points
from analysis.output import OutputError, safe_out_dir
from analysis.prereg import (CLASSIFIERS, G2_FAMILIES, MICROARRAY, NEW_DATASETS, OLD_DATASETS, PILOT_DATASETS, REF_OF,
                             RNASEQ, ROWS_7_DATASETS, ROWS_10_DATASETS, RUNS, STUDY_3B, STUDY_5, families, g2_outcome,
                             log_methods, mutation_claim, repair_claims, run_family)
from analysis.reclassify import ReclassifyError, load_reclassified
from analysis.stats import write_csv

FAMILIES_OF = {"g2": G2_FAMILIES, "study2": ("Study 2",), "study3a": tuple(f"Study 3a {c}" for c in CLASSIFIERS),
               "study3b": ("Study 3b",), "study4": ("Study 4 K=20", "Study 4 K=10"), "mutation": ("Mutation",),
               "study5": ("Study 5",)}
SECTIONS = (*FAMILIES_OF, "descriptive", "rnaseq")
STUDY_2 = ("srbpso_ipk", "srbpso_ip", "srbpso_ipx", "srbpso_ipx_ctl")
V3_BASELINES = ("random_search_v3", "f500_bpso_v3", "sahu2026_v3")
METRICS = ("bacc", "stab", "size")


# ---- which logs are needed ---------------------------------------------------------------------------
def _row_pairs(datasets, rows, ref: str) -> set[tuple[str, str]]:
    return {(d, m) for d in datasets for row in rows for m in log_methods(row, ref)}


def required_pairs(sections, decision: str) -> set[tuple[str, str]]:
    """(dataset, method) of every log that the chosen sections need."""
    ref, fam = REF_OF[decision], families(decision)
    v3_baselines = () if decision == "NO-GO" else V3_BASELINES
    pairs = needed_pairs([t for s in sections for name in FAMILIES_OF.get(s, ()) for t in fam[name]], ref, MICROARRAY)
    if "descriptive" in sections:
        pairs |= _row_pairs(MICROARRAY, (ref, "srbpso", *v3_baselines, *ROWS_10_DATASETS), ref)
        pairs |= _row_pairs(OLD_DATASETS, ROWS_7_DATASETS, ref)
    if "rnaseq" in sections:
        pairs |= _row_pairs(RNASEQ, (ref, "srbpso", *STUDY_2, *STUDY_3B, *STUDY_5, *v3_baselines,
                                     *ROWS_10_DATASETS), ref)
    return pairs


def _check_reclassified(found: dict, decision: str, accept_missing: str | None) -> list[str]:
    """Missing SVM / RF scores of Study 3a; refused unless accepted."""
    missing = []
    for clf in CLASSIFIERS:
        for d, m in sorted(needed_pairs(families(decision)[f"Study 3a {clf}"], REF_OF[decision], MICROARRAY)):
            lacking = [q for q in RUNS if q not in found.get((d, m, clf), {})]
            if lacking:
                missing.append(f"{d}/{m} ({clf}): missing runs {', '.join(map(str, lacking))}")
    if missing and not accept_missing:
        raise CampaignError("incomplete reclassification:\n  " + "\n  ".join(missing))
    return missing


# ---- tables --------------------------------------------------------------------------------------------
def fold_values(values: Values, dataset: str, row: str) -> dict[tuple[int, int], float]:
    """{(run, fold): balanced accuracy} of one row on one dataset."""
    out = {}
    knn = row.endswith("_knn")
    method = log_methods(row, values.ref)[0]
    for q, log in values.logs[(dataset, method)].items():
        if row.startswith("lasso_matched"):
            points = matched_points(log, values.logs[(dataset, values.ref)][q], knn)
            out |= {(q, p["fold"]): p["bacc"] for p in points or []}
        else:
            out |= {(q, f["fold"]): f["test_bacc_knn" if knn else "test_bacc"] for f in log["folds"]}
    return out


def descriptive_rows(values: Values, ref: str, datasets, n_boot: int = 10_000) -> list[dict]:
    """REF against every fixed row, per dataset: Nadeau-Bengio on fold BA and Cliff's delta on run values."""
    out = []
    for d in datasets:
        if values.runs(d, ref, "bacc") is None:
            continue
        ratio = {(q, f["fold"]): f["n_test"] / f["n_train"]
                 for q, log in values.logs[(d, ref)].items() for f in log["folds"]}
        a = fold_values(values, d, ref)
        for row in ROWS_7_DATASETS if d in OLD_DATASETS else ROWS_10_DATASETS:
            rec = {"dataset": d, "first": ref, "second": row}
            if values.runs(d, row, "bacc") is not None:
                b = fold_values(values, d, row)
                nb = nadeau_bengio([a[k] - b[k] for k in sorted(a)], [ratio[k] for k in sorted(a)])
                rec |= {"J": len(a), "nb_mean": nb["mean"], "nb_t": nb["t"], "nb_df": nb["df"], "nb_p": nb["p"]}
            for metric in METRICS:
                x, y = values.runs(d, ref, metric), values.runs(d, row, metric)
                if x is not None and y is not None:
                    delta, lo, hi = cliffs_delta(list(x.values()), list(y.values()), n_boot)
                    rec |= {f"delta_{metric}": delta, f"delta_{metric}_lo": lo, f"delta_{metric}_hi": hi}
            out.append(rec)
    return out


def friedman_tables(values: Values, ref: str) -> list[dict]:
    """Friedman ranks on dataset BA for the two fixed row sets, with z, p and Holm p against REF."""
    out = []
    for datasets, others in ((OLD_DATASETS, ROWS_7_DATASETS), (MICROARRAY, ROWS_10_DATASETS)):
        rows = (ref, *others)
        scores = [[values(d, row, "bacc") for row in rows] for d in datasets]
        head = {"n": len(datasets), "k": len(rows)}
        if any(x is None for line in scores for x in line):
            out.append({**head, "method": "n/a: a value is missing"})
            continue
        r = friedman_vs_control(np.array(scores), 0)
        out += [{**head, "chi2": r["chi2"], "p": r["p"], "nemenyi_cd": r["cd"], "method": m, "avg_rank": rank,
                 "z_vs_ref": z, "p_vs_ref": p, "p_vs_ref_holm": h}
                for m, rank, z, p, h in zip(rows, r["avg_ranks"], r["z"], r["p_control"], r["p_control_holm"])]
    return out


def mean_rows(values: Values, reclassified: dict) -> list[dict]:
    """BA, stability and size of every logged row per dataset; None where a run or a value is missing."""
    out = []
    for d, rows in values.rows.items():
        for row in rows:
            rec = {"dataset": d, "method": row, **{m: values(d, row, m) for m in METRICS}}
            if reclassified:
                rec |= {f"bacc_{c}": values(d, row, f"bacc_{c}") for c in CLASSIFIERS}
            out.append(rec)
    return out


def new_dataset_means(values: Values) -> list[dict]:
    """Mean over the three new datasets of every row that is complete on all of them. No test (n = 3)."""
    rows = [row for row in values.rows.get(NEW_DATASETS[0], {})]
    out = []
    for row in rows:
        per_metric = {m: [values(d, row, m) for d in NEW_DATASETS] for m in METRICS}
        out.append({"method": row, **{m: None if None in v else float(np.mean(v)) for m, v in per_metric.items()}})
    return out


def arm_rows(logs: dict) -> list[dict]:
    """Panels above K (Study 4), repair activity and consensus fallbacks, per dataset and method."""
    out = []
    for (d, m), runs in logs.items():
        folds = [f for log in runs.values() for f in log["folds"]]
        extra = [f.get("extra") or {} for f in folds]
        K = re.search(r"_K(\d+)u", m)
        fallbacks = [e["consensus_fallback"] for e in extra if "consensus_fallback" in e]
        if not K and not fallbacks:
            continue
        calls = sum(e.get("repair_calls", 0) for e in extra)
        out.append({"dataset": d, "method": m, "folds": len(folds), "K": int(K[1]) if K else None,
                    "share_above_K": float(np.mean([f["n_selected"] > int(K[1]) for f in folds])) if K else None,
                    "repair_acted_share": sum(e.get("repair_acted", 0) for e in extra) / calls if calls else None,
                    "consensus_fallback_folds": sum(fallbacks) if fallbacks else None})
    return out


# ---- the report --------------------------------------------------------------------------------------------
def evaluate(args) -> dict[str, object]:
    """Read everything, run the chosen sections and return the content of every output file."""
    decision = read_pilot_decision(args.g1_json)
    ref, fam = REF_OF[decision], families(decision)
    if "study3a" in args.sections and args.reclass_dir is None:
        raise CampaignError("Study 3a needs --reclass-dir (written by analysis.reclassify)")
    pairs = required_pairs(args.sections, decision)
    logs = load_campaign(args.log_dir, pairs)
    accepted = check_complete(logs, pairs, args.accept_missing)
    reclassified = load_reclassified(args.reclass_dir, logs) if args.reclass_dir else {}
    if "study3a" in args.sections:
        lacking = _check_reclassified(reclassified, decision, args.accept_missing)
        if lacking:
            accepted = {"reason": args.accept_missing, "missing": [*(accepted or {}).get("missing", []), *lacking]}
    values = Values(logs, [d for d in (*MICROARRAY, *RNASEQ) if any(p[0] == d for p in pairs)], ref, reclassified)

    names = [n for s in args.sections for n in FAMILIES_OF.get(s, ())]
    results = {n: run_family(fam[n], values, MICROARRAY) for n in names}
    claims: dict = {"pilot_decision": decision, "ref": ref, "accepted_missing": accepted}
    files: dict[str, object] = {}
    if "g2" in args.sections:
        claims["g2"] = g2_outcome(results, decision)
        rest = [d for d in MICROARRAY if d not in PILOT_DATASETS]
        files["sensitivity.csv"] = [r for n in G2_FAMILIES for r in run_family(fam[n], values, rest)]
        files["new_dataset_means.csv"] = new_dataset_means(values)
    if "study4" in args.sections:
        claims["repair"] = repair_claims(results["Study 4 K=20"])
    if "mutation" in args.sections:
        claims["mutation"] = mutation_claim(results["Mutation"])
    if "descriptive" in args.sections:
        files["friedman_v3.csv"] = friedman_tables(values, ref)
        files["descriptive.csv"] = descriptive_rows(values, ref, MICROARRAY)
    tests = [r for n in names for r in results[n]]
    files |= {"tests.csv": tests, "differences.csv": _differences([t for n in names for t in fam[n]], values),
              "dataset_means.csv": mean_rows(values, reclassified), "arms.csv": arm_rows(logs), "claims.json": claims}
    files["stats_v3_summary.md"] = summary(claims, results, files.get("sensitivity.csv", []))
    return files


def _differences(tests, values: Values) -> list[dict]:
    """First minus second method of every test on every dataset."""
    out = []
    for t in tests:
        for d in MICROARRAY:
            a, b = values(d, t.first, t.metric), values(d, t.second, t.metric)
            out.append({"family": t.family, "first": t.first, "second": t.second, "metric": t.metric, "dataset": d,
                        "first_value": a, "second_value": b, "difference": None if None in (a, b) else a - b})
    return out


def summary(claims: dict, results: dict, sensitivity: list[dict]) -> str:
    """Markdown summary with the decisions first and every test after them."""
    lines = ["# Campaign v3: pre-registered tests", "",
             f"Pilot decision: {claims['pilot_decision']}. Reference method (REF): `{claims['ref']}`. "
             "Level 0.05, Holm within each family. Stability comparator for Lasso: `lasso_cv_knn`.", ""]
    if claims["accepted_missing"]:
        lines += [f"**Accepted missing runs** ({claims['accepted_missing']['reason']}):", ""]
        lines += [f"- {m}" for m in claims["accepted_missing"]["missing"]] + [""]
    if "g2" in claims:
        lines += [f"Gate G2 outcome: **{claims['g2']['outcome']}**", ""]
        lines += [f"- {name}: {'yes' if ok else 'no'}" for name, ok in claims["g2"]["checks"].items()] + [""]
    decided = [*claims.get("repair", {}).values(), *([claims["mutation"]] if "mutation" in claims else [])]
    lines += [f"- \"{c['claim']}\": {'met' if c['holds'] else 'not met'}" for c in decided] + ([""] if decided else [])
    for name, rows in results.items():
        lines += [f"## {name}", "", *(f"- {format_test(r)}" for r in rows), ""]
    if sensitivity:
        lines += ["## Sensitivity: G2 without colon and GLI_85 (does not change the outcome)", "",
                  *(f"- {format_test(r)}" for r in sensitivity), ""]
    lines.append("A result that is not significant means \"not shown\", not \"no difference\".")
    return "\n".join(lines) + "\n"


def write_report(files: dict[str, object], out: Path) -> None:
    """Write every file of the report into ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        if name.endswith(".csv"):
            write_csv(out / name, content)
        else:
            text = content if isinstance(content, str) else json.dumps(content, indent=1)
            (out / name).write_text(text, encoding="utf-8")


def main(argv=None) -> int:
    """Command-line entry point; 0 with a report, 2 (nothing written) if the input is refused."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log-dir", nargs="+", required=True, help="log folders, read together (v3 and reused v2 logs)")
    ap.add_argument("--out-dir", required=True, help="folder for the report (never a frozen one)")
    ap.add_argument("--g1-json", required=True, type=Path, help="result file of analysis.g1_gate")
    ap.add_argument("--reclass-dir", default=None, help="output folder of analysis.reclassify (Study 3a)")
    ap.add_argument("--sections", nargs="+", choices=SECTIONS, default=list(SECTIONS))
    ap.add_argument("--accept-missing", metavar="REASON", default=None,
                    help="apply the missing-data rule to runs that cannot be repaired")
    args = ap.parse_args(argv)
    try:
        out = safe_out_dir(args.out_dir, [*args.log_dir, *([args.reclass_dir] if args.reclass_dir else [])])
        if (out / "claims.json").exists():
            raise CampaignError(f"{out} already holds a report and is not overwritten")
        files = evaluate(args)
    except (CampaignError, OutputError, ReclassifyError) as exc:
        print(f"confirmatory: input refused, nothing written: {exc}", file=sys.stderr)
        return 2
    write_report(files, out)
    print(files["stats_v3_summary.md"])
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
