"""Make or check the stored MIC gene rankings of MASA-PSO (PREREGISTRATION_v3.md, Section 10, [C23]).

The ranking needs minepy 1.2.6, whose bundled C file does not compile on Python 3.12. It is made once, in a
separate environment, and stored in ``data/mic_ranks/<dataset>/run_<q>.npz``. The experiment runner needs
only these files. Every ranking uses the outer-training part D_tr of its fold and nothing else.

    python tools/make_mic_ranks.py --datasets colon --runs 99                 # needs minepy
    python tools/make_mic_ranks.py --datasets v3 --runs 1-30 --jobs 4         # the full set
    python tools/make_mic_ranks.py --datasets v3 --runs 1-30 --check          # works without minepy

Existing files are kept, so an interrupted call can be repeated. ``--check`` compares the stored
checksums with the data of this computer and prints what is missing or wrong.

The environment (Linux, Python 3.12 with its header files, a C compiler; about 2 minutes):

    python3.12 -m venv micenv
    micenv/bin/pip install "numpy==1.26.4" "scipy<1.17" scikit-learn "setuptools<70" wheel "cython<3"
    micenv/bin/pip download --no-deps --no-build-isolation --no-binary :all: minepy==1.2.6
    tar xzf minepy-1.2.6.tar.gz
    (cd minepy-1.2.6 && ../micenv/bin/cython minepy/mine.pyx)       # its own compile_pyx.sh
    micenv/bin/pip install --no-build-isolation ./minepy-1.2.6

One file holds, for every outer fold f, ``order_f<f>``: the kept genes, highest MIC first, as column
indices of D_tr (on the RNA-seq cohorts after the expression filter of the fold), and ``meta`` with the
checksum of each D_tr. As in the released code the MIC is taken between a gene scaled to [0, 1] on D_tr
(float32) and the class code as a number, with the default parameters of minepy (alpha 0.6, c 15,
mic_approx). Genes with the same MIC are ordered by gene index.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import io
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.masa_pso import (RANK_DIR, RANK_FORMAT, SETTINGS, RankingError, load_ranking, n_kept,  # noqa: E402
                                rank_path, scale_training, training_checksum)
from common.cv import outer_splits  # noqa: E402
from common.data import fold_genes, load_dataset, resolve_datasets  # noqa: E402

K_OUT_MAX = 5                 # cv.K_out_max of configs/v3.json
MINEPY_VERSION = "1.2.6"


@lru_cache(maxsize=1)
def _dataset(name: str):
    return load_dataset(name)


def training_parts(name: str, q: int):
    """Yield ``(f, X_tr, y_tr)`` for every outer fold of run ``q``, exactly as the runner builds them."""
    ds = _dataset(name)
    for f, (tr, _) in enumerate(outer_splits(ds.y, q, K_OUT_MAX), start=1):
        genes = fold_genes(ds, tr)
        yield f, ds.X[tr] if genes is None else ds.X[tr][:, genes], ds.y[tr]


def _minepy():
    """The MINE class of minepy, after a check of the version."""
    try:
        import minepy
    except ImportError as exc:
        raise SystemExit("minepy is not installed in this environment; see the header of this file") from exc
    version = minepy.__version__
    version = version.decode() if isinstance(version, bytes) else version
    if version != MINEPY_VERSION:
        raise SystemExit(f"minepy {version} found, {MINEPY_VERSION} is pre-registered")
    return minepy.MINE


def mic_scores(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """MIC between every column of ``X`` and the class code, as in the released MIC.py."""
    mine = _minepy()()
    scores = np.empty(X.shape[1])
    for j, gene in enumerate(X.T):
        mine.compute_score(gene, y)
        scores[j] = mine.mic()
    if not np.isfinite(scores).all():
        raise ValueError("minepy returned a value that is not finite")
    return scores


def make(name: str, q: int, directory: Path) -> tuple[Path, float]:
    """Write the ranking file of one run; returns its path and the CPU seconds of the MIC."""
    frac, arrays, checksums, seconds = SETTINGS["mic_top_frac"], {}, {}, {}
    for f, X_tr, y_tr in training_parts(name, q):
        t0 = time.process_time()
        order = np.argsort(-mic_scores(scale_training(X_tr), y_tr), kind="stable")[: n_kept(X_tr.shape[1], frac)]
        seconds[f] = round(time.process_time() - t0, 2)
        arrays[f"order_f{f}"] = order.astype(np.uint16 if X_tr.shape[1] <= 2**16 else np.uint32)
        checksums[f] = training_checksum(X_tr, y_tr, name)
    meta = {"format": RANK_FORMAT, "dataset": name, "run": q, "top_frac": frac, "minepy": MINEPY_VERSION,
            "dataset_sha256": _dataset(name).sha256, "d_tr_sha256": checksums, "cpu_s": seconds}
    buffer = io.BytesIO()
    np.savez_compressed(buffer, meta=np.array(json.dumps(meta)), **arrays)
    path = rank_path(name, q, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(buffer.getvalue())
    os.replace(tmp, path)
    return path, sum(seconds.values())


def check(name: str, q: int, directory: Path) -> str | None:
    """None if the file of one run is present and fits the data of this computer, else the reason."""
    try:
        for f, X_tr, y_tr in training_parts(name, q):
            load_ranking(X_tr, y_tr, name, q, f, SETTINGS["mic_top_frac"], directory)
    except RankingError as exc:
        return str(exc)
    return None


def _parse_runs(spec: str) -> list[int]:
    """Run numbers of a list such as ``1-30`` or ``1,5,99``."""
    runs = []
    for part in spec.split(","):
        first, _, last = part.partition("-")
        runs.extend(range(int(first), int(last or first) + 1))
    return runs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--datasets", nargs="+", required=True, help="names or groups of common/data.py, e.g. v3")
    parser.add_argument("--runs", required=True, help="for example 1-30 or 99")
    parser.add_argument("--jobs", type=int, default=1, help="processes")
    parser.add_argument("--check", action="store_true", help="only check the stored files (no minepy needed)")
    parser.add_argument("--out", type=Path, default=RANK_DIR, help="folder of the rankings")
    args = parser.parse_args(argv)
    tasks = [(name, q) for name in resolve_datasets(args.datasets) for q in _parse_runs(args.runs)]
    if args.check:
        problems = [p for name, q in tasks if (p := check(name, q, args.out))]
        print("\n".join([*problems, f"{len(tasks) - len(problems)} of {len(tasks)} files are correct"]))
        return 1 if problems else 0
    _minepy()
    todo = [t for t in tasks if not rank_path(*t, args.out).exists()]
    print(f"{len(tasks) - len(todo)} files exist, {len(todo)} to make", flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(make, name, q, args.out) for name, q in todo]
        for future in as_completed(futures):
            path, seconds = future.result()
            print(f"{path}  {path.stat().st_size} bytes  {seconds:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
