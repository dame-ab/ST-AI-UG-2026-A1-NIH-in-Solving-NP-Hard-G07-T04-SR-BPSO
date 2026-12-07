"""SVG figures (guideline 4.1 / rubric: SVG convergence trajectories and boxplots).

    python -m analysis.plots --ref srbpso

Writes to results/figures/:
    convergence.svg           mean best-so-far F per iteration (30 runs), one panel per dataset
    convergence_size.svg      mean ||gbest||_0 per iteration, same layout
    ablation_convergence.svg  SR-BPSO vs. its ablation variants
    box_accuracy.svg          test accuracy over the 30 runs, per method and dataset
    box_size.svg              selected subset size over the 30 runs

Each method has one fixed colour and line style in every figure (colour follows the method, not
its rank), so it is never identified by colour alone; every multi-series panel has a legend.
Text stays as text in the SVG (svg.fonttype = none) so it can be edited and searched.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis.logs import load_logs, mean_curves, per_run_values  # noqa: E402
from common.config import FIGURE_DIR, LOG_DIR  # noqa: E402
from common.data import DATASETS  # noqa: E402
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
}
# ablation variants: one neutral ink each with distinct dashes; the full model keeps slot 1
ABL_STYLE = {
    "srbpso_V1": ("#191919", (0, (4, 2)), "s"),
    "srbpso_V2": ("#666666", (0, (1, 1.5)), "^"),
    "srbpso_V3": ("#ec4647", (0, (6, 2, 1, 2)), "v"),
    "srbpso_V4": ("#6a4ce2", (0, (2, 2)), "D"),
    "srbpso_V5": ("#f47230", (0, (8, 2)), "X"),
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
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
    return ABL_STYLE.get(m) or STYLE.get(m) or ("#999999", "-", "o")


def _label(m: str) -> str:
    """Display label of a method from the registry, or the raw name."""
    return METHODS[m].label if m in METHODS else m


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


def main(argv=None) -> int:
    """Command-line entry point: draw every figure from the logs."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", default="srbpso")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--log-dir", default=str(LOG_DIR))
    ap.add_argument("--out-dir", default=str(FIGURE_DIR))
    ap.add_argument("--png", action="store_true", help="also write PNG copies (200 dpi)")
    args = ap.parse_args(argv)
    global SAVE_PNG
    SAVE_PNG = args.png

    logs = load_logs(args.log_dir)
    out = Path(args.out_dir)
    present = {m for (_, m) in logs}
    meta_main = [m for m, s in METHODS.items() if s.kind == "metaheuristic" and s.group == "main" and m in present]
    abl = [m for m, s in METHODS.items() if s.group == "ablation" and m in present]

    convergence(logs, args.datasets, meta_main, out / "convergence.svg")
    convergence(logs, args.datasets, meta_main, out / "convergence_size.svg", key="size_curve",
                ylabel=r"$\|\mathbf{gbest}\|_0$", band=False)
    if abl and args.ref in present:
        convergence(logs, args.datasets, [args.ref] + abl, out / "ablation_convergence.svg")

    order = [args.ref] + [m for m in METHODS if m != args.ref and METHODS[m].group == "main"] + \
            ["lasso_cv", "lasso_cv_knn", "lasso_matched", "lasso_matched_knn"]
    rows = {d: {m: v for m, v in per_run_values(logs, d, args.ref).items()
                if m not in METHODS or METHODS[m].group == "main"} for d in args.datasets}
    boxplots(rows, order, out / "box_accuracy.svg")
    boxplots(rows, order, out / "box_size.svg", field="size", ylabel=r"selected genes $\|\mathbf{s}\|_0$")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
