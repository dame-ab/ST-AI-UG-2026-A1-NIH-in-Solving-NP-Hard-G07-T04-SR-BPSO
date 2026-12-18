"""Dataset loader for the seven scikit-feature cancer microarray benchmarks (paper Table 4).

The first five are the benchmarks of the first submission (campaign v1). GLI_85 (glioma) and
CLL_SUB_111 (B-cell chronic lymphocytic leukaemia) were added in the Phase 2 revision (campaign v2,
decision D2) so that the benchmark covers more than 10,000 genes (22,283 and 11,340).

The files are the MATLAB ``.mat`` files distributed at
https://jundongl.github.io/scikit-feature/datasets.html . Each holds ``X`` (n x N) and ``Y`` (n x 1).
No gene is removed, imputed or transformed here: the only pre-processing (z-scoring) is always
estimated on training data inside the experiment code.
"""
from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io as sio

from .config import DATA_DIR

BASE_URL = "https://jundongl.github.io/scikit-feature/files/datasets/{name}.mat"
DATASETS = ("colon", "ALLAML", "GLIOMA", "lung", "Prostate_GE", "GLI_85", "CLL_SUB_111")


@dataclass(frozen=True)
class Dataset:
    """One benchmark loaded into memory, with labels remapped to ``0..C-1``."""

    name: str
    X: np.ndarray          # (n, N) float64 expression matrix
    y: np.ndarray          # (n,) int labels remapped to 0..C-1 (sorted original label order)
    labels: np.ndarray     # original label values, index = remapped label
    sha256: str            # checksum of the .mat file, logged for reproducibility

    @property
    def n(self) -> int:
        """Number of samples (rows of ``X``)."""
        return self.X.shape[0]

    @property
    def N(self) -> int:
        """Number of genes (columns of ``X``)."""
        return self.X.shape[1]

    @property
    def C(self) -> int:
        """Number of classes."""
        return len(self.labels)


def dataset_path(name: str, data_dir: Path = DATA_DIR) -> Path:
    """Local path of ``name``.mat inside ``data_dir`` (the file may not exist yet)."""
    return Path(data_dir) / f"{name}.mat"


def download(name: str, data_dir: Path = DATA_DIR, force: bool = False) -> Path:
    """Download ``name``.mat into ``data_dir`` unless it is already present.

    The file is written to a ``.part`` file first and renamed only when complete, so an
    interrupted download never leaves a truncated ``.mat`` behind.

    Args:
        name: one of ``DATASETS``.
        data_dir: target directory (created if missing).
        force: download again even if the file exists.

    Returns:
        Path of the downloaded file.
    """
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; expected one of {DATASETS}")
    path = dataset_path(name, data_dir)
    if path.exists() and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(BASE_URL.format(name=name), timeout=120) as resp, open(tmp, "wb") as fh:
        while chunk := resp.read(1 << 16):
            fh.write(chunk)
    tmp.replace(path)
    return path


def _sha256(path: Path) -> str:
    """SHA-256 hex digest of a file, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dataset(name: str, data_dir: Path = DATA_DIR, auto_download: bool = True) -> Dataset:
    """Load a benchmark and check that it is well formed.

    Args:
        name: one of ``DATASETS``.
        data_dir: directory holding the ``.mat`` files.
        auto_download: fetch the file if it is missing; otherwise raise.

    Returns:
        The dataset with float64 ``X`` and integer labels ``y`` in ``0..C-1``.

    Raises:
        FileNotFoundError: if the file is missing and ``auto_download`` is False.
        ValueError: if ``X`` and ``Y`` disagree in length or ``X`` has non-finite values.
    """
    path = dataset_path(name, data_dir)
    if not path.exists():
        if not auto_download:
            raise FileNotFoundError(path)
        download(name, data_dir)
    mat = sio.loadmat(path)
    X = np.asarray(mat["X"], dtype=np.float64)
    y_raw = np.asarray(mat["Y"]).ravel()
    labels, y = np.unique(y_raw, return_inverse=True)   # remap e.g. {1, 2} or {-1, 1} to {0, 1}
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"{name}: X has {X.shape[0]} rows but Y has {y.shape[0]}")
    if not np.isfinite(X).all():
        raise ValueError(f"{name}: non-finite values present")
    return Dataset(name=name, X=X, y=y.astype(np.int64), labels=labels, sha256=_sha256(path))


def profile(ds: Dataset, K_out_max: int = 5) -> dict:
    """Statistics reported in paper Table 4, computed from the file (K_in: experiments/profile_datasets.py)."""
    counts = np.bincount(ds.y, minlength=ds.C)
    k_out = min(K_out_max, int(counts.min()))
    return {
        "dataset": ds.name,
        "n": ds.n,
        "N": ds.N,
        "C": ds.C,
        "class_sizes": "/".join(str(c) for c in sorted(counts, reverse=True)),
        "IR": round(float(counts.max() / counts.min()), 2),
        "N_over_n": round(ds.N / ds.n, 1),
        "K_out": k_out,
        "min": float(ds.X.min()),
        "max": float(ds.X.max()),
        "n_unique_values": int(np.unique(ds.X).size),
        "constant_genes": int((ds.X.std(axis=0) == 0).sum()),
        "sha256": ds.sha256,
    }
