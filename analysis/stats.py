"""Statistics and tables (paper Section 4.1, "Evaluation metrics and statistical protocol").

For every method and dataset the 30 per-run values (fold means) of test accuracy, subset size,
training fitness F and wall-clock time are summarised by mean, standard deviation and best value.
The reference method (SR-BPSO by default) is compared with every other method by a two-sided
Wilcoxon signed-rank test on the paired per-run values at alpha = 0.05; Holm's correction is
applied across the comparisons on each dataset (separately for the accuracy tests and the
fitness tests).

Optimality gap (metaheuristics only): for run q, F*_q is the lowest run-mean fitness reached by
any compared metaheuristic; gap = mean_q (F_q - F*_q) * 100, in percentage points of F. It is
absolute, not relative: F* can be ~1e-5 (zero inner-CV error), which makes a ratio meaningless.
With alpha = 0.99, one point of F is almost one point of inner-CV error rate.
The ablation table reports Delta F the same way, (F_variant - F_full) * 100 percentage points,
next to the relative change.

Phase 2 additions (revision R3, R5): balanced accuracy (BA) and subset stability (Nogueira,
Kuncheva, Jaccard; see analysis/metrics.py) per run; Wilcoxon + Holm on BA and stability; a
win/tie/loss table of the reference against every other method; and the Friedman test with the
Nemenyi critical difference (Demsar, JMLR 7, 2006), both across datasets (on mean BA per dataset)
and within each dataset (on the 30 paired runs).

Campaign v3: a new reference takes the SR-BPSO row, only runs 1-30 are read, and nothing is tested or
compared on F, because the objectives differ (PREREGISTRATION_v3.md, section 7). The pre-registered
across-dataset tests are in analysis/g2_gate.py and analysis/confirmatory.py.

    python -m analysis.stats --log-dir results/logs_v2 --out-dir <new folder>
    python -m analysis.stats --ref srbpso_v3a --log-dir results/logs_v3 results/logs_v2 --out-dir results/tables_v3
    python -m analysis.stats --log-dir results/logs --recompute-v1-bacc --out-dir <new folder>   # v1 logs

Outputs in --out-dir (never a frozen folder): per_run.csv, comparison.csv, comparison.tex, ablation.csv,
ablation.tex, sparsity_ablation.csv, wtl.csv, wtl.tex, wtl_stab.csv, wtl_size.csv, friedman.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon

from analysis.logs import ENET_ROWS, LASSO_ROWS, LogError, load_logs, logged_datasets, machine_note, per_run_values
from analysis.machines import MachineMap
from analysis.output import OutputError, safe_out_dir
from experiments.methods import METHODS

ALPHA = 0.05
CONFIRMATORY_RUNS = range(1, 31)      # pilot (31-35) and smoke (99) runs never enter a table


# ---- tests ------------------------------------------------------------------------------------
def holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (NaN entries are left out and stay NaN)."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    idx = np.flatnonzero(~np.isnan(p))
    if idx.size == 0:
        return out.tolist()
    order = idx[np.argsort(p[idx], kind="stable")]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out.tolist()


def paired_wilcoxon(a: dict[int, float], b: dict[int, float]) -> tuple[float, int, float]:
    """Two-sided Wilcoxon signed-rank test on runs present in both. Returns (p, n_pairs, median diff a-b)."""
    qs = sorted(set(a) & set(b))
    x = np.array([a[q] for q in qs], dtype=float)
    y = np.array([b[q] for q in qs], dtype=float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if x.size == 0:
        return math.nan, 0, math.nan
    d = x - y
    if np.allclose(d, 0.0):
        return 1.0, int(x.size), 0.0
    return float(wilcoxon(x, y, zero_method="wilcox", alternative="two-sided").pvalue), int(x.size), float(np.median(d))


def nemenyi_cd(k: int, n: int, alpha: float = ALPHA) -> float:
    """Nemenyi critical difference of average ranks for k methods on n blocks (Demsar 2006).

    CD = q_alpha * sqrt(k (k + 1) / (6 n)), with q_alpha the studentized-range quantile / sqrt(2).
    """
    q = studentized_range.ppf(1.0 - alpha, k, np.inf) / math.sqrt(2.0)
    return float(q * math.sqrt(k * (k + 1) / (6.0 * n)))


def friedman_nemenyi(scores: np.ndarray, higher_is_better: bool = True) -> dict:
    """Friedman test on an (n blocks x k methods) score matrix, plus Nemenyi's CD.

    Ranks are computed within each block (rank 1 = best; ties get the average rank).

    Returns:
        dict with ``k``, ``n``, ``chi2``, ``p``, ``F_F`` (Iman-Davenport statistic), ``cd`` and
        ``avg_ranks`` (one per method, same order as the columns).
    """
    X = np.asarray(scores, dtype=float)
    n, k = X.shape
    ranks = np.vstack([rankdata(-row if higher_is_better else row) for row in X])
    avg = ranks.mean(axis=0)
    chi2, p = friedmanchisquare(*X.T)
    denom = n * (k - 1) - chi2
    ff = float((n - 1) * chi2 / denom) if denom > 0 else math.inf
    return {"k": k, "n": n, "chi2": float(chi2), "p": float(p), "F_F": ff,
            "cd": nemenyi_cd(k, n), "avg_ranks": avg.tolist()}


def wtl_symbol(p_holm: float, diff: float) -> str:
    """'+' if the reference is significantly better, '-' if significantly worse, '=' otherwise.

    ``diff`` is reference minus other on a higher-is-better metric; NaN p gives 'n/a'.
    """
    if p_holm is None or math.isnan(p_holm):
        return "n/a"
    if p_holm < ALPHA and diff > 0:
        return "+"
    if p_holm < ALPHA and diff < 0:
        return "-"
    return "="


def _stats(vals: list[float], best: str) -> tuple[float, float, float]:
    """(mean, sample std, best) of the non-NaN values; ``best`` is "max" or "min"."""
    v = np.array([x for x in vals if not np.isnan(x)], dtype=float)
    if v.size == 0:
        return math.nan, math.nan, math.nan
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0, float(v.max() if best == "max" else v.min())


def _group(name: str) -> str:
    """Registry group of a row; the expanded Lasso and Elastic Net rows count as "main"."""
    if name in METHODS:
        return METHODS[name].group
    return "main" if name in LASSO_ROWS or name in ENET_ROWS else "unregistered"


def main_rows(rows: dict, ref: str) -> dict:
    """The rows of the main comparison: the frozen "main" group. A new reference (campaign v3) takes
    the SR-BPSO row."""
    replaced = "srbpso" if _group(ref) != "main" else None
    return {m: v for m, v in rows.items() if m == ref or (_group(m) == "main" and m != replaced)}


# ---- tables -----------------------------------------------------------------------------------
def comparison_rows(rows: dict, dataset: str, ref: str, compare_fitness: bool = True) -> list[dict]:
    """Summary rows of the main comparison on one dataset, with Holm-adjusted p-values vs. ``ref``.

    ``compare_fitness`` = False leaves out the optimality gap and the tests on F (campaign v3).
    """
    main = main_rows(rows, ref)
    meta = [m for m, v in main.items() if compare_fitness and next(iter(v.values()))["kind"] == "metaheuristic"]
    # optimality gap reference: best run-mean F over the compared metaheuristics, per run
    f_star = {}
    for m in meta:
        for q, r in main[m].items():
            f_star[q] = min(f_star.get(q, math.inf), r["fitness"])

    out = []
    for m, v in main.items():
        acc = {q: r["acc"] for q, r in v.items()}
        fit = {q: r["fitness"] for q, r in v.items()}
        row = {"dataset": dataset, "method": m, "label": next(iter(v.values()))["label"], "runs": len(v)}
        row["acc_mean"], row["acc_std"], row["acc_best"] = _stats(list(acc.values()), "max")
        bacc = {q: r.get("bacc", math.nan) for q, r in v.items()}
        stab = {q: r.get("stab", math.nan) for q, r in v.items()}
        row["bacc_mean"], row["bacc_std"], row["bacc_best"] = _stats(list(bacc.values()), "max")
        row["stab_mean"], row["stab_std"], _ = _stats(list(stab.values()), "max")
        row["kun_mean"], row["kun_std"], _ = _stats([r.get("kun", math.nan) for r in v.values()], "max")
        row["jac_mean"], row["jac_std"], _ = _stats([r.get("jac", math.nan) for r in v.values()], "max")
        row["size_mean"], row["size_std"], _ = _stats([r["size"] for r in v.values()], "min")
        row["F_mean"], row["F_std"], row["F_best"] = _stats(list(fit.values()), "min")
        row["time_mean"], _, _ = _stats([r["time"] for r in v.values()], "min")
        row["gap_pp"] = (float(np.mean([(fit[q] - f_star[q]) * 100 for q in fit if q in f_star]))
                          if m in meta and f_star else math.nan)
        if m != ref and ref in main:
            ref_acc = {q: r["acc"] for q, r in main[ref].items()}
            row["p_acc"], row["n_pairs"], row["dmed_acc"] = paired_wilcoxon(ref_acc, acc)
            row["p_bacc"], row["n_pairs_bacc"], row["dmed_bacc"] = paired_wilcoxon(
                {q: r.get("bacc", math.nan) for q, r in main[ref].items()}, bacc)
            row["p_stab"], _, row["dmed_stab"] = paired_wilcoxon(
                {q: r.get("stab", math.nan) for q, r in main[ref].items()}, stab)
            row["p_size"], _, row["dmed_size"] = paired_wilcoxon(
                {q: r["size"] for q, r in main[ref].items()}, {q: r["size"] for q, r in v.items()})
            if m in meta:
                row["p_F"], _, row["dmed_F"] = paired_wilcoxon({q: r["fitness"] for q, r in main[ref].items()}, fit)
        out.append(row)
    for key in ("p_acc", "p_bacc", "p_stab", "p_F", "p_size"):
        adj = holm([r.get(key, math.nan) for r in out])
        for r, a in zip(out, adj):
            r[key + "_holm"] = a
    ref_row = next((r for r in out if r["method"] == ref), None)
    for r in out:
        if r["method"] == ref or ref_row is None:
            continue
        for metric, better in (("bacc", 1), ("stab", 1), ("size", -1)):      # a smaller panel is better
            d = r.get(f"dmed_{metric}", math.nan)
            if not d or math.isnan(d):          # median difference 0 or missing: use the mean difference
                d = ref_row[f"{metric}_mean"] - r[f"{metric}_mean"]
            r[f"wtl_{metric}"] = wtl_symbol(r.get(f"p_{metric}_holm", math.nan), better * d)
    order = {m: i for i, m in enumerate([*METHODS, *LASSO_ROWS])}
    out.sort(key=lambda r: (r["method"] == ref, order.get(r["method"], math.inf)))
    return out


def ablation_rows(rows: dict, dataset: str, ref: str) -> list[dict]:
    """Summary rows of the ablation study on one dataset: each variant against the full ``ref``."""
    if ref not in rows:
        return []
    variants = [m for m in rows if _group(m) == "ablation"]
    if not variants:
        return []
    full = rows[ref]
    fF = {q: r["fitness"] for q, r in full.items()}
    fmean = float(np.nanmean(list(fF.values())))
    out = []
    for m in [ref] + sorted(variants):
        v = rows[m]
        F = {q: r["fitness"] for q, r in v.items()}
        row = {"dataset": dataset, "method": m, "label": next(iter(v.values()))["label"], "runs": len(v)}
        row["F_mean"], row["F_std"], row["F_best"] = _stats(list(F.values()), "min")
        row["acc_mean"], row["acc_std"], _ = _stats([r["acc"] for r in v.values()], "max")
        row["bacc_mean"], row["bacc_std"], _ = _stats([r.get("bacc", math.nan) for r in v.values()], "max")
        row["stab_mean"], _, _ = _stats([r.get("stab", math.nan) for r in v.values()], "max")
        row["size_mean"], _, _ = _stats([r["size"] for r in v.values()], "min")
        row["time_mean"], _, _ = _stats([r["time"] for r in v.values()], "min")
        row["dF_pp"] = (row["F_mean"] - fmean) * 100 if m != ref else 0.0
        row["dF_pct"] = (row["F_mean"] - fmean) / fmean * 100 if m != ref else 0.0
        if m != ref:
            row["p_F"], row["n_pairs"], row["dmed_F"] = paired_wilcoxon(fF, F)
            row["p_acc"], _, _ = paired_wilcoxon({q: r["acc"] for q, r in full.items()},
                                                 {q: r["acc"] for q, r in v.items()})
            row["p_bacc"], _, row["dmed_bacc"] = paired_wilcoxon({q: r.get("bacc", math.nan) for q, r in full.items()},
                                                                 {q: r.get("bacc", math.nan) for q, r in v.items()})
        out.append(row)
    for key in ("p_F", "p_acc", "p_bacc"):
        adj = holm([r.get(key, math.nan) for r in out])
        for r, a in zip(out, adj):
            r[key + "_holm"] = a
    return out


# ---- output -----------------------------------------------------------------------------------
def _fmt_p(p: float) -> str:
    """Format a p-value for LaTeX ("--" when missing)."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "--"
    return "$<0.001$" if p < 1e-3 else f"{p:.3f}"


def _f(x, nd=4, pct=False):
    """Format a number with ``nd`` decimals, or as a percentage ("--" when missing)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{x:.2f}\\%" if pct else f"{x:.{nd}f}"


def _tex_escape(s: str) -> str:
    """Escape the LaTeX special characters that occur in method and dataset names."""
    return s.replace("_", r"\_").replace("%", r"\%")


def write_csv(path, rows: list[dict]) -> None:
    """Write dict rows to CSV; the header is the union of keys in first-seen order."""
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def read_csv(path) -> list[dict]:
    """Rows of a CSV file as dictionaries of strings."""
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def comparison_tex(all_rows: list[dict], ref: str) -> str:
    """LaTeX tabular of the main comparison; the best mean accuracy per dataset is bold."""
    lines = [r"\begin{tabular}{llcccccc}", r"\toprule",
             r"Dataset & Method & Acc. mean $\pm$ std & Best acc. & $\lVert\mathbf{s}\rVert_0$ & "
             r"$F$ mean $\pm$ std & Gap (pp) & $p$ (Holm) \\", r"\midrule"]
    datasets = list(dict.fromkeys(r["dataset"] for r in all_rows))
    for d in datasets:
        rs = [r for r in all_rows if r["dataset"] == d]
        best_acc = max(r["acc_mean"] for r in rs)
        for i, r in enumerate(rs):
            acc = f"{r['acc_mean']:.4f} $\\pm$ {r['acc_std']:.4f}"
            if math.isclose(r["acc_mean"], best_acc):
                acc = r"\textbf{" + acc + "}"
            F = "--" if math.isnan(r["F_mean"]) else f"{r['F_mean']:.4f} $\\pm$ {r['F_std']:.4f}"
            p = "ref." if r["method"] == ref else _fmt_p(r.get("p_acc_holm", math.nan))
            name = _tex_escape(r["label"])
            if r["method"] == ref:
                name = r"\textbf{" + name + " (ours)}"
            lines.append(f"{_tex_escape(d) if i == 0 else ''} & {name} & {acc} & {r['acc_best']:.4f} & "
                         f"{r['size_mean']:.1f} & {F} & {_f(r['gap_pp'], 2)} & {p} \\\\")
        lines.append(r"\midrule" if d != datasets[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def ablation_tex(all_rows: list[dict], ref: str) -> str:
    """LaTeX tabular of the ablation study."""
    lines = [r"\begin{tabular}{llccccc}", r"\toprule",
             r"Dataset & Variant & $F$ mean $\pm$ std & $\Delta F$ (pp) & Acc. mean & "
             r"$\lVert\mathbf{s}\rVert_0$ & $p_F$ (Holm) \\", r"\midrule"]
    datasets = list(dict.fromkeys(r["dataset"] for r in all_rows))
    for d in datasets:
        rs = [r for r in all_rows if r["dataset"] == d]
        for i, r in enumerate(rs):
            name = _tex_escape(r["label"])
            dF = "ref." if r["method"] == ref else f"{r['dF_pp']:+.2f}"
            p = "ref." if r["method"] == ref else _fmt_p(r.get("p_F_holm", math.nan))
            lines.append(f"{_tex_escape(d) if i == 0 else ''} & {name} & {r['F_mean']:.4f} $\\pm$ {r['F_std']:.4f} & "
                         f"{dF} & {r['acc_mean']:.4f} & {r['size_mean']:.1f} & {p} \\\\")
        lines.append(r"\midrule" if d != datasets[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


SPARSITY_ROWS = [("bpso_unrepaired", "Unrepaired BPSO (no size pressure)"),
                 ("bpso", "Soft-penalty BPSO"), ("f500_bpso", "Filter-first BPSO (F-500)")]


def sparsity_rows(rows: dict, dataset: str, ref: str, alpha: float = 0.99) -> list[dict]:
    """4-row sparsity ablation (D11): how sparsity is enforced, each row against the hard-repaired
    reference (Wilcoxon + Holm on BA). F of the alpha = 1 row is re-scored at the common alpha from
    its logged inner error and size, so all four F values are on one scale."""
    if ref not in rows:
        return []
    out = []
    for m, label in SPARSITY_ROWS + [(ref, "Hard-repaired SR-BPSO (ours)")]:
        if m not in rows:
            continue
        v = rows[m]
        row = {"dataset": dataset, "method": m, "label": label, "runs": len(v)}
        row["bacc_mean"], row["bacc_std"], _ = _stats([r["bacc"] for r in v.values()], "max")
        row["size_mean"], row["size_std"], _ = _stats([r["size"] for r in v.values()], "min")
        row["stab_mean"], _, _ = _stats([r["stab"] for r in v.values()], "max")
        row["F_mean"], row["F_std"], _ = _stats([r.get("F_common", r["fitness"]) for r in v.values()], "min")
        row["time_mean"], _, _ = _stats([r["time"] for r in v.values()], "min")
        if m != ref:
            row["p_bacc"], _, row["dmed_bacc"] = paired_wilcoxon({q: r["bacc"] for q, r in rows[ref].items()},
                                                                 {q: r["bacc"] for q, r in v.items()})
        out.append(row)
    adj = holm([r.get("p_bacc", math.nan) for r in out])
    for r, a in zip(out, adj):
        r["p_bacc_holm"] = a
    return out


def wtl_table(comp: list[dict], ref: str, metric: str = "bacc", not_counted=()) -> list[dict]:
    """One row per compared method: its win/tie/loss symbol on every dataset and the totals.

    The symbols are from the reference's point of view ('+' = reference significantly better).
    Datasets in ``not_counted`` are shown but do not enter the totals.
    """
    datasets = list(dict.fromkeys(r["dataset"] for r in comp))
    methods = list(dict.fromkeys(r["method"] for r in comp if r["method"] != ref))
    out = []
    for m in methods:
        row = {"method": m, "label": next(r["label"] for r in comp if r["method"] == m)}
        for d in datasets:
            hit = [r for r in comp if r["dataset"] == d and r["method"] == m]
            row[d] = hit[0].get(f"wtl_{metric}", "n/a") if hit else "n/a"
        syms = [row[d] for d in datasets if d not in not_counted]
        row["W/T/L"] = f"{syms.count('+')}/{syms.count('=')}/{syms.count('-')}"
        out.append(row)
    return out


def wtl_tex(rows: list[dict], datasets: list[str]) -> str:
    """LaTeX tabular of the win/tie/loss table ($+$/$=$/$-$ per dataset, totals last)."""
    sym = {"+": "$+$", "=": "$=$", "-": "$-$", "n/a": "--"}
    lines = [r"\begin{tabular}{l" + "c" * len(datasets) + "c}", r"\toprule",
             "Method & " + " & ".join(_tex_escape(d) for d in datasets) + r" & W/T/L \\", r"\midrule"]
    for r in rows:
        lines.append(_tex_escape(r["label"]) + " & " + " & ".join(sym[r[d]] for d in datasets)
                     + f" & {r['W/T/L']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def friedman_rows(comp: list[dict], per_run_rows: list[dict], metric: str = "bacc") -> list[dict]:
    """Friedman + Nemenyi across datasets (on per-dataset means) and within each dataset (on runs).

    Only methods with a finite value in every block take part; a scope with fewer than three
    such methods or two blocks is skipped.
    """
    out = []
    datasets = list(dict.fromkeys(r["dataset"] for r in comp))
    means = {(r["dataset"], r["method"]): r.get(f"{metric}_mean", math.nan) for r in comp}
    methods = [m for m in dict.fromkeys(r["method"] for r in comp)
               if all(not math.isnan(means.get((d, m), math.nan)) for d in datasets)]
    if len(methods) >= 3 and len(datasets) >= 2:
        X = np.array([[means[(d, m)] for m in methods] for d in datasets])
        res = friedman_nemenyi(X)
        out.append({"scope": "across datasets", "dataset": "all", "metric": metric, **res,
                    "methods": ";".join(methods),
                    "avg_ranks": ";".join(f"{x:.3f}" for x in res["avg_ranks"])})
    for d in datasets:
        runs: dict[str, dict[int, float]] = {}
        for r in per_run_rows:
            if r["dataset"] == d and not math.isnan(r.get(metric, math.nan)):
                runs.setdefault(r["method"], {})[r["run"]] = r[metric]
        if not runs:
            continue
        common = set.intersection(*(set(v) for v in runs.values()))
        ms = [m for m in runs if len(common) >= 2]
        if len(ms) < 3:
            continue
        qs = sorted(common)
        X = np.array([[runs[m][q] for m in ms] for q in qs])
        res = friedman_nemenyi(X)
        out.append({"scope": "within dataset", "dataset": d, "metric": metric, **res,
                    "methods": ";".join(ms), "avg_ranks": ";".join(f"{x:.3f}" for x in res["avg_ranks"])})
    return out


def add_common_f(logs: dict) -> None:
    """Re-score unrepaired BPSO (alpha = 1) at the common alpha, for the sparsity table (in place)."""
    for (_, m), runs in logs.items():
        if m != "bpso_unrepaired":
            continue
        for log in runs.values():
            N = log.get("n_genes")
            for fr in log["folds"]:
                if N and "inner_cv_error" in fr:
                    fr["F_common"] = 0.99 * fr["inner_cv_error"] + 0.01 * fr["n_selected"] / N


def build_tables(logs: dict, datasets, ref: str, machines: MachineMap) -> dict:
    """Rows of per_run, comparison, ablation and sparsity_ablation over ``datasets``, and whether any
    log is from campaign v3 (key ``v3``).

    The ablation and sparsity tables exist only for the v2 reference (one objective throughout).
    """
    v3 = any(log.get("config", {}).get("campaign") == "v3" for runs in logs.values() for log in runs.values())
    per_run, comp, abl, spars = [], [], [], []
    for d in datasets:
        rows = per_run_values(logs, d, ref, machines)
        if not rows:
            continue
        for m, v in rows.items():
            for q, r in sorted(v.items()):
                per_run.append({"dataset": d, "method": m, "run": q,
                                **{k: r.get(k, math.nan) for k in ("acc", "bacc", "size", "fitness", "time",
                                                                   "stab", "kun", "jac")}})
        comp += comparison_rows(rows, d, ref, compare_fitness=not v3)
        if v3:
            continue
        abl += ablation_rows(rows, d, ref)
        for q, r in rows.get("bpso_unrepaired", {}).items():
            vals = [fr["F_common"] for fr in logs[(d, "bpso_unrepaired")][q]["folds"] if "F_common" in fr]
            r["F_common"] = float(np.mean(vals)) if vals else math.nan
        spars += sparsity_rows(rows, d, ref)
    return {"per_run": per_run, "comparison": comp, "ablation": abl, "sparsity_ablation": spars, "v3": v3}


def _friedman_input(tables: dict) -> tuple[list[dict], list[dict]]:
    """Comparison and per-run rows for ``friedman_rows``. RNA-seq cohorts are left out; in campaign v3
    the within-dataset tests use the main rows only (v2 used every logged row)."""
    from analysis.prereg import RNASEQ          # local: analysis.prereg uses the tests of this module
    comp = [r for r in tables["comparison"] if r["dataset"] not in RNASEQ]
    main = {(r["dataset"], r["method"]) for r in comp}
    per_run = [r for r in tables["per_run"] if r["dataset"] not in RNASEQ
               and (not tables["v3"] or (r["dataset"], r["method"]) in main)]
    return comp, per_run


def _write_tables(tables: dict, out: Path, ref: str) -> None:
    """Write every table and print the win/tie/loss counts and the Friedman results."""
    from analysis.prereg import RNASEQ          # local: analysis.prereg uses the tests of this module
    out.mkdir(parents=True, exist_ok=True)
    comp, abl = tables["comparison"], tables["ablation"]
    for name in ("per_run", "comparison", "ablation", "sparsity_ablation"):
        write_csv(out / f"{name}.csv", tables[name])
    if comp:
        (out / "comparison.tex").write_text(comparison_tex(comp, ref), encoding="utf-8")
    if abl:
        (out / "ablation.tex").write_text(ablation_tex(abl, ref), encoding="utf-8")
    if any(r["method"] == ref for r in comp):
        wtl = wtl_table(comp, ref, not_counted=RNASEQ)
        write_csv(out / "wtl.csv", wtl)
        (out / "wtl.tex").write_text(wtl_tex(wtl, list(dict.fromkeys(r["dataset"] for r in comp))),
                                     encoding="utf-8")
        for metric in ("stab", "size"):
            write_csv(out / f"wtl_{metric}.csv", wtl_table(comp, ref, metric, RNASEQ))
        for r in wtl:
            print(f"W/T/L (BA) {ref} vs {r['label']:22s} {r['W/T/L']}")
    fr = friedman_rows(*_friedman_input(tables))
    write_csv(out / "friedman.csv", fr)
    for r in fr:
        print(f"Friedman {r['scope']:15s} {r['dataset']:12s} k={r['k']} n={r['n']} "
              f"chi2={r['chi2']:.2f} p={r['p']:.2e} CD={r['cd']:.3f}")


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", default="srbpso", help="reference method for the paired tests")
    ap.add_argument("--datasets", nargs="+", default=None, help="default: every logged dataset")
    ap.add_argument("--log-dir", nargs="+", required=True, help="one or more log folders, read together")
    ap.add_argument("--out-dir", required=True, help="folder for the tables (never a frozen one)")
    ap.add_argument("--machine-map", default=None, help="JSON file that names the laptops (analysis/machines.json)")
    ap.add_argument("--recompute-v1-bacc", action="store_true",
                    help="rebuild balanced accuracy of v1 logs from their stored genes (in memory)")
    return ap


def main(argv=None) -> int:
    """Command-line entry point: build every table from the logs and print a summary."""
    args = _parser().parse_args(argv)
    try:
        out = safe_out_dir(args.out_dir, args.log_dir)
        machines = MachineMap.read(args.machine_map)
        logs = load_logs(args.log_dir)
    except (OutputError, LogError, OSError, KeyError, ValueError) as exc:
        print(f"stats: nothing written: {exc}", file=sys.stderr)
        return 2
    logs = {key: {q: log for q, log in runs.items() if q in CONFIRMATORY_RUNS} for key, runs in logs.items()}
    logs = {key: runs for key, runs in logs.items() if runs}
    datasets = args.datasets or logged_datasets(logs)
    add_common_f(logs)
    if args.recompute_v1_bacc:
        from analysis.recompute_v1 import add_v1_bacc
        print(f"recomputed balanced accuracy for {add_v1_bacc(logs)} folds (every one matched its logged accuracy)")
    tables = build_tables(logs, datasets, args.ref, machines)
    _write_tables(tables, out, args.ref)
    comp = tables["comparison"]
    for r in comp:
        p = r.get("p_acc_holm", math.nan)
        print(f"{r['dataset']:12s} {r['label']:22s} acc {r['acc_mean']:.4f}+/-{r['acc_std']:.4f}  "
              f"|s| {r['size_mean']:6.1f}  F {_f(r['F_mean'])}  gap {_f(r['gap_pp'], 2)}pp  "
              f"p_holm {_fmt_p(p).replace('$', '')}  (n={r['runs']})")
    for note in filter(None, (machine_note(logs, d, machines) for d in datasets)):
        print(note)
    if not any(r["method"] == args.ref for r in comp):
        print(f"note: reference method {args.ref!r} has no logs yet; p-values and Lasso-matched rows are omitted")
    print(f"tables written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
