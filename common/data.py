"""Dataset loader: the scikit-feature microarray benchmarks (paper Table 4) and two TCGA cohorts.

Seven microarray sets belong to campaigns v1 and v2: the five benchmarks of the first submission,
and GLI_85 (glioma) and CLL_SUB_111 (B-cell chronic lymphocytic leukaemia), added in the Phase 2
revision (decision D2) so that the benchmark covers more than 10,000 genes (22,283 and 11,340).
Campaign v3 adds TOX_171, SMK_CAN_187, Carcinom and the RNA-seq cohorts TCGA_STAD and TCGA_UCEC
(PREREGISTRATION_v3.md section 5).

The microarray files are the MATLAB ``.mat`` files distributed at
https://jundongl.github.io/scikit-feature/datasets.html . Each holds ``X`` (n x N) and ``Y`` (n x 1),
and no gene names. No gene is removed, imputed or transformed here: the only pre-processing
(z-scoring) is always estimated on training data inside the experiment code. The TCGA cohorts are
built by ``common/tcga.py``; their genes are filtered per outer fold with ``fold_genes``.

Every file is downloaded on first use and refused if its SHA-256 differs from the registered one.
``python -m common.data [names or groups]`` downloads and checks files without running anything.
"""
from __future__ import annotations

import hashlib
import http.client
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io as sio

from . import tcga
from .config import DATA_DIR

BASE_URL = "https://jundongl.github.io/scikit-feature/files/datasets/{name}.mat"
# The v2 datasets. "all datasets" means these seven in every v2 command, so this tuple never grows.
DATASETS = ("colon", "ALLAML", "GLIOMA", "lung", "Prostate_GE", "GLI_85", "CLL_SUB_111")
NEW_DATASETS = ("TOX_171", "SMK_CAN_187", "Carcinom")
TCGA_DATASETS = tuple(tcga.COHORTS)
DATASET_GROUPS = {
    "all": DATASETS,
    "new": NEW_DATASETS,
    "microarray": DATASETS + NEW_DATASETS,          # the ten sets of the across-dataset tests
    "tcga": TCGA_DATASETS,
    "v3": DATASETS + NEW_DATASETS + TCGA_DATASETS,
}

# SHA-256 of the data file of every dataset (the expression file for TCGA), as pre-registered. The
# seven v2 values also equal ``dataset_sha256`` in the frozen v2 logs.
DATASET_SHA256 = {
    "colon": "ffcdeba03eb67cec403fa1dc9f827c22a6e2c57786bf3e01dfe1b4b3e25e0a2f",
    "ALLAML": "068afe0fe1021932e1e7d801294c267de8aeaa9d41899acfac024e72b0d44c1e",
    "GLIOMA": "c31cd32edd770c7a102729839e670e588bc959a591e0eae5a0676c9ca11d4c4f",
    "lung": "ecd10b5edd8bd5c710ffb4c0c90c832d6279124331c16b8e71e82ba6f0db4f79",
    "Prostate_GE": "050b598534dbc662f23e30f39b41354b61d02ab8567837bcf9b1091c1c636ab4",
    "GLI_85": "c1170b0b7ef8dc8e5d4982deb179da81035c766a5c2b74aff55270d65007b57a",
    "CLL_SUB_111": "2084fd7418479f70d8c3d9b46bd7e8525c6c1e46b78be7222e389b0c8cf9643f",
    "TOX_171": "f52f57e61775b7830c84750456d7fadfd220d1cc8eed26419c3390eb9216cc84",
    "SMK_CAN_187": "96ff62a9dad001b4bb28a5c31f69e9c41fb1f42d02e4b39c31e4a57b46238aa7",
    "Carcinom": "d4858d40e0f49254fc92a5471eb90114da45742ed7108f6ba4feb468c9ab9c3a",
    "TCGA_STAD": "0dad0cc6dc8681fc473a5de1abb62998fcc7d9db80e295c9d4e77fef98e4ebd5",
    "TCGA_UCEC": "4ed49194b637309a71efcc37baa4089dd4ceb13f16a718fcd9bd45ae6574be0e",
}
# Identical pairs of samples, as 0-based rows (kept, removed) of the file (choice C19: rows 113 and 160).
DUPLICATE_ROWS = {"Carcinom": (112, 159)}

MAX_ATTEMPTS = 6               # failed attempts in a row, without any new byte, before giving up
LOCK_POLL_S = 0.5              # pause between two looks at the lock of another process
TIMEOUT_S = 60                 # silence on the connection after which an attempt has failed
_NETWORK_ERRORS = (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError, ssl.SSLError)


class ChecksumError(ValueError):
    """A data file is not the registered one."""


@dataclass(frozen=True)
class Source:
    """One file to download: local name, address and registered checksum."""

    filename: str
    url: str
    sha256: str


_TCGA_SHARED = (
    Source("TCGASubtype.20170308.tsv.gz",
           "https://pancanatlas.xenahubs.net/download/TCGASubtype.20170308.tsv.gz",
           "fa8f77e8b1075805befb6b39c0196b66c588c97fcb057d8ab1a2e321c6041975"),
    Source("gencode.v36.annotation.gtf.gz",
           "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_36/gencode.v36.annotation.gtf.gz",
           "81359865bab048361cbeaf91c9441aac4c700b63978e6691d579d78bf2322d30"),
)


def _sources(name: str) -> tuple[Source, ...]:
    """Files of one dataset; the first one carries the checksum that identifies the dataset."""
    if name not in tcga.COHORTS:
        return (Source(f"{name}.mat", BASE_URL.format(name=name), DATASET_SHA256[name]),)
    filename = f"{name.replace('_', '-')}.star_counts.tsv.gz"
    return (Source(filename, f"https://gdc.xenahubs.net/download/{filename}", DATASET_SHA256[name]),
            *_TCGA_SHARED)


SOURCES = {name: _sources(name) for name in DATASET_GROUPS["v3"]}


@dataclass(frozen=True)
class Dataset:
    """One benchmark loaded into memory, with labels remapped to ``0..C-1``."""

    name: str
    X: np.ndarray          # (n, N) float64 expression matrix
    y: np.ndarray          # (n,) int labels remapped to 0..C-1 (sorted original label order)
    labels: np.ndarray     # original label values, index = remapped label
    sha256: str            # checksum of the data file, logged for reproducibility
    samples: tuple[str, ...] | None = None        # TCGA barcodes; None for the .mat files
    gene_ids: np.ndarray | None = None            # Ensembl IDs, one per column; None if unknown
    gene_symbols: np.ndarray | None = None        # gene symbols, one per column; None if unknown
    low_expression_filter: bool = False           # True: apply fold_genes() in every outer fold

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


def resolve_datasets(names: list[str]) -> list[str]:
    """Expand group names (``DATASET_GROUPS``) into dataset names, in order and without repeats."""
    resolved = [d for name in names for d in DATASET_GROUPS.get(name, (name,))]
    for name in resolved:
        _check_name(name)
    return list(dict.fromkeys(resolved))


def _check_name(name: str) -> None:
    if name not in SOURCES:
        raise ValueError(f"unknown dataset {name!r}; expected one of {tuple(SOURCES)}")


def dataset_path(name: str, data_dir: Path = DATA_DIR) -> Path:
    """Local path of the data file of ``name`` inside ``data_dir`` (the file may not exist yet)."""
    _check_name(name)
    return Path(data_dir) / SOURCES[name][0].filename


def _sha256(path: Path) -> str:
    """SHA-256 hex digest of a file, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify(path: Path, sha256: str) -> None:
    """Raise ``ChecksumError`` unless ``path`` is the registered file. The file is never modified."""
    actual = _sha256(path)
    if actual != sha256:
        raise ChecksumError(f"{path}: SHA-256 is {actual}, expected {sha256}. This is not the registered "
                            "file; move it away and run the command again to download it.")


def _size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def _receive(url: str, part: Path) -> None:
    """Append the missing bytes of ``url`` to ``part``; start over if the server cannot resume."""
    have = _size(part)
    request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    try:
        response = urllib.request.urlopen(request, timeout=TIMEOUT_S)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and have:        # nothing left to send; the checksum decides
            return
        raise
    with response:
        resumed = response.status == 206
        if resumed and not re.match(rf"bytes {have}-", response.headers.get("Content-Range", "")):
            raise http.client.HTTPException(f"unexpected range {response.headers.get('Content-Range')!r}")
        length = response.headers.get("Content-Length")
        with open(part, "ab" if resumed else "wb") as fh:
            start = fh.tell()
            while chunk := response.read(1 << 16):
                fh.write(chunk)
            received = fh.tell() - start
    if length is not None and received < int(length):
        raise ConnectionError(f"connection closed after {received} of {length} bytes")


def _receive_all(source: Source, part: Path) -> None:
    """Call ``_receive`` until the file is complete, waiting longer after every fruitless attempt."""
    best, failures = _size(part), 0
    while True:
        try:
            _receive(source.url, part)
            return
        except _NETWORK_ERRORS as exc:
            permanent = isinstance(exc, urllib.error.HTTPError) and exc.code < 500 and exc.code not in (408, 429)
            failures = 1 if _size(part) > best else failures + 1
            best = max(best, _size(part))
            if permanent or failures >= MAX_ATTEMPTS:
                raise ConnectionError(f"could not download {source.url}: {exc}. Run the command again to "
                                      f"continue; {_size(part)} bytes are kept in {part}.") from exc
            time.sleep(2 ** failures)


def _try_lock(fh) -> bool:
    """Take the exclusive lock of an open file without waiting; the system frees it if the process dies."""
    try:
        if sys.platform == "win32":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


@contextmanager
def _exclusive(path: Path):
    """Only one process at a time gets past this for one ``path``; the others wait."""
    lock, told = path.with_name(path.name + ".lock"), False
    while True:
        try:
            fh = open(lock, "ab")
        except PermissionError:                 # Windows: being removed by the process that had it
            fh = None
        if fh is not None:
            if _try_lock(fh):
                # the file may have been removed by its last owner between open and lock
                if sys.platform == "win32" or (lock.exists() and os.path.samestat(os.fstat(fh.fileno()), lock.stat())):
                    break
                fh.close()
                continue
            fh.close()
        if not told:
            print(f"waiting for another process that downloads {path.name}", file=sys.stderr, flush=True)
            told = True
        time.sleep(LOCK_POLL_S)
    try:
        yield
    finally:
        if sys.platform != "win32":
            lock.unlink(missing_ok=True)        # while it is still locked
        fh.close()
        if sys.platform == "win32":
            try:
                lock.unlink(missing_ok=True)
            except PermissionError:             # another process has opened it and removes it later
                pass


def fetch(source: Source, data_dir: Path = DATA_DIR, force: bool = False) -> Path:
    """Download one file into ``data_dir`` unless it is already there.

    Bytes go to ``<filename>.part``. Dropped connections are resumed, also by a later call. The file
    gets its final name only after its SHA-256 is verified, so an incomplete or wrong file is never
    taken for a complete one. If another process is downloading the same file, this one waits for it.

    Raises:
        ConnectionError: if the server cannot be reached; the partial file is kept for the next call.
        ChecksumError: if the complete download is not the registered file; it is removed.
    """
    path = Path(data_dir) / source.filename
    if path.exists() and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with _exclusive(path):
        if path.exists() and not force:         # finished by the process we waited for
            return path
        return _download(source, path)


def _download(source: Source, path: Path) -> Path:
    """Download ``source`` to ``path``; the caller holds the lock."""
    part = path.with_name(path.name + ".part")
    had_old_bytes = _size(part) > 0
    print(f"downloading {source.url}", file=sys.stderr, flush=True)
    while True:
        _receive_all(source, part)
        try:
            _verify(part, source.sha256)
        except ChecksumError as exc:
            part.unlink()
            if had_old_bytes:               # the old bytes may be at fault: one clean download
                had_old_bytes = False
                continue
            raise ChecksumError(f"{source.url} has changed or was corrupted on the way "
                                f"(the download was removed): {exc}") from None
        part.replace(path)
        return path


def download(name: str, data_dir: Path = DATA_DIR, force: bool = False) -> Path:
    """Download every file of dataset ``name`` that is not in ``data_dir`` yet (see ``fetch``).

    Returns:
        Path of the data file (the expression file for a TCGA cohort).
    """
    _check_name(name)
    return [fetch(source, data_dir, force) for source in SOURCES[name]][0]


def _drop_duplicate(name: str, X: np.ndarray, y: np.ndarray, kept: int, dropped: int):
    """Remove row ``dropped`` after checking that it is a copy of row ``kept`` with the same label."""
    if not (np.array_equal(X[kept], X[dropped]) and y[kept] == y[dropped]):
        raise ValueError(f"{name}: rows {kept + 1} and {dropped + 1} are not identical")
    return np.delete(X, dropped, axis=0), np.delete(y, dropped)


def _load_mat(name: str, path: Path) -> Dataset:
    """Read one scikit-feature file."""
    mat = sio.loadmat(path)
    X = np.asarray(mat["X"], dtype=np.float64)
    y_raw = np.asarray(mat["Y"]).ravel()
    if X.shape[0] != y_raw.shape[0]:
        raise ValueError(f"{name}: X has {X.shape[0]} rows but Y has {y_raw.shape[0]}")
    if name in DUPLICATE_ROWS:
        X, y_raw = _drop_duplicate(name, X, y_raw, *DUPLICATE_ROWS[name])
    labels, y = np.unique(y_raw, return_inverse=True)   # remap e.g. {1, 2} or {-1, 1} to {0, 1}
    if not np.isfinite(X).all():
        raise ValueError(f"{name}: non-finite values present")
    return Dataset(name=name, X=X, y=y.astype(np.int64), labels=labels, sha256=DATASET_SHA256[name])


def load_dataset(name: str, data_dir: Path = DATA_DIR, auto_download: bool = True) -> Dataset:
    """Load a benchmark and check that it is well formed.

    Args:
        name: one of ``DATASET_GROUPS["v3"]``.
        data_dir: directory holding the data files.
        auto_download: fetch missing files; otherwise raise.

    Returns:
        The dataset with float64 ``X`` and integer labels ``y`` in ``0..C-1``. A TCGA cohort holds all
        19,944 genes; apply ``fold_genes`` in every outer fold.

    Raises:
        FileNotFoundError: if a file is missing and ``auto_download`` is False.
        ChecksumError: if a file is not the registered one.
        ValueError: if the name is unknown or the content is not as expected.
    """
    _check_name(name)
    paths = [Path(data_dir) / source.filename for source in SOURCES[name]]
    for source, path in zip(SOURCES[name], paths):
        if not path.exists():
            if not auto_download:
                raise FileNotFoundError(path)
            fetch(source, data_dir)
        _verify(path, source.sha256)
    if name not in tcga.COHORTS:
        return _load_mat(name, paths[0])
    c = tcga.build_cohort(*paths, tcga.COHORTS[name])
    return Dataset(name=name, X=c.X, y=c.y, labels=c.labels, sha256=DATASET_SHA256[name], samples=c.samples,
                   gene_ids=c.gene_ids, gene_symbols=c.gene_symbols, low_expression_filter=True)


def fold_genes(ds: Dataset, train_idx: np.ndarray) -> np.ndarray | None:
    """Genes that every method may use in one outer fold, or None if the dataset has no gene filter.

    For a TCGA cohort: sorted column indices of the genes with CPM >= 1 in at least 10% of the
    outer-training samples. The outer test samples and the labels are not looked at. For a microarray
    set the result is None and the fold must be built exactly as in campaign v2.

    Use in the runner, once per outer fold, before anything else sees the data::

        genes = fold_genes(ds, tr)
        X_tr, X_te = ds.X[tr], ds.X[te]
        if genes is not None:
            X_tr, X_te = X_tr[:, genes], X_te[:, genes]
        ...
        selected = idx if genes is None else genes[idx]     # log indices among all ds.N genes

    Logs keep ``n_genes = ds.N`` (19,944), which is also N in the stability estimator.
    """
    return tcga.expressed_genes(ds.X[train_idx]) if ds.low_expression_filter else None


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


def main(argv: list[str] | None = None) -> None:
    """Download and check datasets: ``python -m common.data [names or groups]`` (default: v3)."""
    names = sys.argv[1:] if argv is None else argv
    for name in resolve_datasets(names or ["v3"]):
        ds = load_dataset(name)
        print(f"{name:12s} ok  n={ds.n} N={ds.N} C={ds.C}", flush=True)


if __name__ == "__main__":
    main()
