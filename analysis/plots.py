"""SVG figures (guideline 4.1 / rubric: SVG convergence trajectories and boxplots).

    python -m analysis.plots --ref srbpso_v3a --log-dir results/logs_v3 results/logs_v2 --out-dir results/figures_v3

Writes to --out-dir (never a frozen folder):
    convergence.svg           mean best-so-far F per iteration (30 runs), one panel per dataset
    convergence_size.svg      mean ||gbest||_0 per iteration, same layout
    ablation_convergence.svg  SR-BPSO vs. its ablation variants
    box_accuracy.svg          test accuracy over the 30 runs, per method and dataset
    box_size.svg              selected subset size over the 30 runs
    box_bacc.svg              balanced accuracy over the 30 runs (when logged or recomputed)
    box_stability.svg         Nogueira stability of the 5 outer-fold subsets of each run
    cd_bacc.svg               Nemenyi critical-difference diagram of mean balanced-accuracy ranks
                              across datasets (Friedman test, Demsar 2006)

Convergence curves are drawn only for methods that minimise the same objective as the reference.
Each method has one fixed colour and line style in every figure (colour follows the method, not
its rank), so it is never identified by colour alone; every multi-series panel has a legend.
Text stays as text in the SVG (svg.fonttype = none) so it can be edited and searched.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis.logs import LogError, load_logs, logged_datasets, mean_curves, per_run_values  # noqa: E402
from analysis.output import OutputError, safe_out_dir  # noqa: E402
from analysis.prereg import RNASEQ  # noqa: E402
from analysis.stats import CONFIRMATORY_RUNS, comparison_rows, friedman_rows, main_rows  # noqa: E402
from experiments.methods import METHODS  # noqa: E402

# Reference categorical palette (light mode), assigned in fixed order to fixed methods.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STYLE = {  # method -> (colour, line style, marker)
    "srbpso":            (SLOTS[0], "-",  "o"),
    "random_search":     (SLOTS[1], (0, (4, 2)), "s"),
    "bpso":              (SLOTS[2], (0, (1, 1.5)), "^"),
    "bgwo":              (SLOTS[3], (0, (6, 2, 1, 2)), "v"),
    "f500_bpso":         (SLOTS[4], (0, (2, 2)), "D"),
    "lasso_cv":          (SLOTS[5], "-", "P"),
    "lasso_cv_knn":      (SLOTS[5], "-", "P"),
    "lasso_matched":     (SLOTS[6], "-", "X"),
    "lasso_matched_knn": (SLOTS[6], "-", "X"),
    "elastic_net":       ("#191919", "-", "p"),
    "elastic_net_knn":   ("#191919", "-", "p"),
    "mrmr":              (SLOTS[7], (0, (3, 1)), "8"),
    "sahu2026":          ("#666666", (0, (5, 2, 1, 2)), "d"),
    "bpso_unrepaired":   (SLOTS[2], (0, (1, 3)), "<"),
}
# ablation variants: one neutral ink each with distinct dashes; the full model keeps slot 1
ABL_STYLE = {
    "srbpso_V1": ("#191919", (0, (4, 2)), "s"),
    "srbpso_V2": ("#666666", (0, (1, 1.5)), "^"),
    "srbpso_V3": ("#ec4647", (0, (6, 2, 1, 2)), "v"),
    "srbpso_V4": ("#6a4ce2", (0, (2, 2)), "D"),
    "srbpso_V5": ("#f47230", (0, (8, 2)), "X"),
    "srbpso_V6": ("#00b894", (0, (3, 1, 1, 1)), "P"),
    "srbpso_H1": ("#f2a600", (0, (5, 1)), "*"),
    "srbpso_H2": ("#ee7fac", (0, (1, 1)), "h"),
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
REPORTED = ("srbpso_v3a", "srbpso_v3b", "srbpso_ipk")   # a new reference takes the SR-BPSO style
V3_BASELINES = ("random_search_v3", "f500_bpso_v3", "sahu2026_v3")      # share the v3 objective
SAVE_PNG = False  # set by --png (PNG copies for slides / previews)

plt.rcParams.update({
    "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.edgecolor": TEXT2,
    "axes.labelcolor": TEXT,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "legend.frameon": False,
    "lines.linewidth": 1.6,
})


def _style(m: str):
    """Colour, line style and marker of a method (grey fallback for unknown names)."""
    m = "srbpso" if m in REPORTED else m.removesuffix("_v3")
    return ABL_STYLE.get(m) or STYLE.get(m) or ("#999999", "-", "o")


def _label(m: str) -> str:
    """Display label of a method from the registry or the expanded Lasso / Elastic Net rows."""
    from analysis.logs import ENET_ROWS, LASSO_ROWS
    if m in METHODS:
        return METHODS[m].label
    return LASSO_ROWS.get(m) or ENET_ROWS.get(m, (m,))[0]


def _grid(n: int):
    """Figure with ``n`` panels in up to three columns; unused panels are hidden."""
    cols = min(3, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 2.6 * rows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat


def _finish(fig, handles, labels, path: Path):
    """Add the shared legend, save the figure as SVG (and PNG if requested) and close it."""
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 5),
                   bbox_to_anchor=(0.5, -0.01), fontsize=8, handlelength=3)
    fig.tight_layout(rect=(0, 0.07 if handles else 0, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    if SAVE_PNG:
        fig.savefig(path.with_suffix(".png"), format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def convergence(logs, datasets, methods, path: Path, key="curve", ylabel="best-so-far fitness $F$",
                band=True):
    """One panel per dataset: mean of a per-iteration curve over runs, with a +/- 1 std band."""
    ds = [d for d in datasets if any(mean_curves(logs, d, m, key) is not None for m in methods)]
    if not ds:
        return
    fig, axes = _grid(len(ds))
    seen = {}
    for ax, d in zip(axes, ds):
        for m in methods:
            C = mean_curves(logs, d, m, key)
            if C is None:
                continue
            col, ls, _ = _style(m)
            x = np.arange(C.shape[1])
            mu = C.mean(0)
            (h,) = ax.plot(x, mu, color=col, linestyle=ls, label=_label(m))
            if band and C.shape[0] > 1:
                sd = C.std(0, ddof=1)
                ax.fill_between(x, mu - sd, mu + sd, color=col, alpha=0.12, linewidth=0)
            seen.setdefault(_label(m), h)
        ax.set_title(f"{d}  (n = {C.shape[0]} runs)", fontsize=9, color=TEXT, loc="left")
        ax.set_xlabel("iteration $t$")
        ax.set_ylabel(ylabel)
    _finish(fig, list(seen.values()), list(seen), path)


def boxplots(rows_by_ds: dict, methods_order, path: Path, field="acc", ylabel="test accuracy"):
    """One panel per dataset: distribution of a per-run value over the 30 runs for each method."""
    ds = [d for d, rows in rows_by_ds.items() if rows]
    if not ds:
        return
    fig, axes = _grid(len(ds))
    for ax, d in zip(axes, ds):
        rows = rows_by_ds[d]
        ms = [m for m in methods_order if m in rows]
        data = [[r[field] for r in rows[m].values() if not np.isnan(r[field])] for m in ms]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=True,
                        medianprops={"color": TEXT, "linewidth": 1.4},
                        whiskerprops={"color": TEXT2, "linewidth": 0.9},
                        capprops={"color": TEXT2, "linewidth": 0.9},
                        flierprops={"marker": "o", "markersize": 3, "markerfacecolor": "none",
                                    "markeredgecolor": TEXT2})
        for patch, m in zip(bp["boxes"], ms):
            col = _style(m)[0]
            patch.set_facecolor(col)
            patch.set_alpha(0.55)
            patch.set_edgecolor(col)
        ax.set_xticks(range(1, len(ms) + 1))
        ax.set_xticklabels([rows[m][next(iter(rows[m]))]["label"] for m in ms], rotation=35, ha="right", fontsize=7.5)
        ax.set_title(d, fontsize=9, color=TEXT, loc="left")
        ax.set_ylabel(ylabel)
        if field == "size":  # sizes span ~10 to ~3,500 genes: log scale keeps the sparse methods readable
            ax.set_yscale("log")
        ax.grid(axis="x", visible=False)
    _finish(fig, [], [], path)


def cd_diagram(avg_ranks: dict[str, float], cd: float, n_blocks: int, path: Path, title: str = "") -> None:
    """Critical-difference diagram: methods on an average-rank axis (1 = best, left), with a bar
    joining every maximal group whose ranks differ by less than the Nemenyi CD."""
    items = sorted(avg_ranks.items(), key=lambda kv: kv[1])
    k = len(items)
    fig, ax = plt.subplots(figsize=(6.6, 0.9 + 0.28 * k))
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(-(k // 2 + 2.5), 2.2)
    ax.axis("off")
    ax.hlines(0, 1, k, color=TEXT, linewidth=1.0)
    for r in range(1, k + 1):
        ax.vlines(r, 0, 0.18, color=TEXT, linewidth=0.8)
        ax.text(r, 0.35, str(r), ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.hlines(1.45, 1, 1 + cd, color=TEXT, linewidth=1.4)
    ax.vlines([1, 1 + cd], 1.35, 1.55, color=TEXT, linewidth=1.0)
    ax.text(1 + cd / 2, 1.65, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    half = (k + 1) // 2
    for i, (m, r) in enumerate(items):          # best half labelled on the left, rest on the right
        left = i < half
        y = -(i + 1) * 0.55 if left else -(k - i) * 0.55
        x_text = 0.6 if left else k + 0.4
        ax.plot([r, r, x_text], [0, y, y], color=TEXT2, linewidth=0.8)
        ax.text(x_text + (-0.05 if left else 0.05), y, f"{_label(m)} ({r:.2f})", ha="right" if left else "left",
                va="center", fontsize=8, color=_style(m)[0] if m in STYLE or m in ABL_STYLE else TEXT)
    # cliques: maximal runs of consecutive methods whose rank span is below CD
    ranks = [r for _, r in items]
    groups = []
    for i in range(k):
        j = i
        while j + 1 < k and ranks[j + 1] - ranks[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in groups):
            groups.append((i, j))
    for g, (i, j) in enumerate(groups):
        y = -0.25 - 0.12 * g
        ax.hlines(y, ranks[i] - 0.03, ranks[j] + 0.03, color=TEXT, linewidth=2.2)
    if title:
        ax.set_title(f"{title}  (N = {n_blocks})", fontsize=9, color=TEXT, loc="left")
    _finish(fig, [], [], path)


def objective(logs, method: str) -> str | None:
    """The search objective of a method as text: its fitness settings and inner repeats."""
    log = next((log for (_, m), runs in logs.items() if m == method for log in runs.values()), None)
    if log is None:
        return None
    cfg = log.get("effective_config") or log["config"]
    return json.dumps([cfg["fitness"], cfg.get("cv", {}).get("K_in_repeats", 1)], sort_keys=True)


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", default="srbpso")
    ap.add_argument("--datasets", nargs="+", default=None, help="default: every logged dataset")
    ap.add_argument("--log-dir", nargs="+", required=True, help="one or more log folders, read together")
    ap.add_argument("--out-dir", required=True, help="folder for the figures (never a frozen one)")
    ap.add_argument("--png", action="store_true", help="also write PNG copies (200 dpi)")
    ap.add_argument("--recompute-v1-bacc", action="store_true",
                    help="rebuild balanced accuracy of v1 logs from their stored genes (in memory)")
    return ap


def _draw_convergence(logs, datasets, ref: str, out: Path) -> None:
    """Convergence figures of the main metaheuristics and of the ablation variants."""
    present = {m for (_, m) in logs}
    same = [m for m in METHODS if m in present and METHODS[m].kind == "metaheuristic"
            and objective(logs, m) == objective(logs, ref if ref in present else m)]
    meta_main = [m for m in METHODS if m in same and (METHODS[m].group == "main" or m == ref or m in V3_BASELINES)]
    abl = [m for m, s in METHODS.items() if s.group == "ablation" and m in same]
    convergence(logs, datasets, meta_main, out / "convergence.svg")
    convergence(logs, datasets, meta_main, out / "convergence_size.svg", key="size_curve",
                ylabel=r"$\|\mathbf{gbest}\|_0$", band=False)
    if abl and ref in present:
        convergence(logs, datasets, [ref] + abl, out / "ablation_convergence.svg")


def _draw_boxplots(rows: dict, ref: str, out: Path) -> None:
    """Box plots of accuracy, size, balanced accuracy and stability over the runs."""
    order = [ref] + [m for m in METHODS if m != ref and METHODS[m].group == "main"] + \
            ["lasso_cv", "lasso_cv_knn", "lasso_matched", "lasso_matched_knn"]
    boxplots(rows, order, out / "box_accuracy.svg")
    boxplots(rows, order, out / "box_size.svg", field="size", ylabel=r"selected genes $\|\mathbf{s}\|_0$")
    for field, name, ylabel in (("bacc", "box_bacc", "balanced accuracy"),
                                ("stab", "box_stability", "stability (Nogueira)")):
        kept = {d: {m: v for m, v in r.items() if any(not np.isnan(x[field]) for x in v.values())}
                for d, r in rows.items()}
        boxplots(kept, order, out / f"{name}.svg", field=field, ylabel=ylabel)


def main(argv=None) -> int:
    """Command-line entry point: draw every figure from the logs."""
    args = _parser().parse_args(argv)
    global SAVE_PNG
    SAVE_PNG = args.png
    try:
        out = safe_out_dir(args.out_dir, args.log_dir)
        logs = load_logs(args.log_dir)
    except (OutputError, LogError) as exc:
        print(f"plots: nothing written: {exc}", file=sys.stderr)
        return 2
    logs = {key: kept for key, runs in logs.items()
            if (kept := {q: log for q, log in runs.items() if q in CONFIRMATORY_RUNS})}
    if args.recompute_v1_bacc:
        from analysis.recompute_v1 import add_v1_bacc
        add_v1_bacc(logs)
    datasets = args.datasets or logged_datasets(logs)
    _draw_convergence(logs, datasets, args.ref, out)
    rows = {d: main_rows(per_run_values(logs, d, args.ref), args.ref) for d in datasets}
    _draw_boxplots(rows, args.ref, out)

    comp = [r for d in datasets if d not in RNASEQ and rows[d]
            for r in comparison_rows(rows[d], d, args.ref, compare_fitness=False)]
    across = [f for f in friedman_rows(comp, []) if f["scope"] == "across datasets"]
    if across:
        f = across[0]
        ranks = dict(zip(f["methods"].split(";"), (float(x) for x in f["avg_ranks"].split(";"))))
        cd_diagram(ranks, f["cd"], f["n"], out / "cd_bacc.svg",
                   title=f"Mean balanced-accuracy ranks; Friedman p = {f['p']:.2g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
