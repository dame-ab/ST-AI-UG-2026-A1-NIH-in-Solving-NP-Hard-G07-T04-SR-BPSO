"""Tests of the campaign v3 data code (PREREGISTRATION_v3.md section 5).

Run:  python -m tests.test_v3_data   (pytest collects the file too)

Nothing here downloads from the internet: the downloader is tested against a local HTTP server and
the TCGA construction on small synthetic files. Tests on the real files are skipped when a file is
not in data/raw yet (fetch them with ``python -m common.data``). No selector or classifier is run.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import numpy as np
import scipy.io as sio

from common import data, tcga
from common.config import RESULTS_DIR, ROOT
from common.cv import inner_splits, outer_splits
from srbpso import relief

V2_NAMES = ("colon", "ALLAML", "GLIOMA", "lung", "Prostate_GE", "GLI_85", "CLL_SUB_111")


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


@contextmanager
def _raises(exc, match=""):
    """Check that the block raises ``exc`` with a message that matches ``match``."""
    try:
        yield
    except exc as err:
        assert re.search(match, str(err), flags=re.S), f"{err!s} does not match {match!r}"
    else:
        raise AssertionError(f"{exc.__name__} not raised")


def _in_tmp(test):
    """Call ``test`` with a fresh temporary directory."""
    def run():
        with tempfile.TemporaryDirectory() as folder:
            test(Path(folder))
    run.__name__ = test.__name__
    return run


def _load_or_skip(name: str) -> data.Dataset:
    try:
        return data.load_dataset(name, auto_download=False)
    except FileNotFoundError as exc:
        raise unittest.SkipTest(f"not downloaded: {exc}") from exc


# ---- names and checksums ------------------------------------------------------------------------
def test_all_still_means_the_seven_v2_datasets():
    assert data.DATASETS == V2_NAMES
    assert data.resolve_datasets(["all"]) == list(V2_NAMES)


def test_named_groups_expand_without_repeats_and_reject_unknown_names():
    assert data.resolve_datasets(["new"]) == ["TOX_171", "SMK_CAN_187", "Carcinom"]
    assert data.resolve_datasets(["tcga"]) == ["TCGA_STAD", "TCGA_UCEC"]
    assert data.resolve_datasets(["microarray"]) == [*V2_NAMES, "TOX_171", "SMK_CAN_187", "Carcinom"]
    assert len(data.resolve_datasets(["v3"])) == 12
    assert data.resolve_datasets(["lung", "all"]) == ["lung", *(d for d in V2_NAMES if d != "lung")]
    with _raises(ValueError, match="unknown dataset"):
        data.resolve_datasets(["leukemia"])


def test_checksums_equal_the_preregistration():
    text = (ROOT / "PREREGISTRATION_v3.md").read_text(encoding="utf-8")
    table = dict(re.findall(r"^\| `?(\w+)`?[^|]*\|.*`([0-9a-f]{64})` \|$", text, flags=re.M))
    assert table == data.DATASET_SHA256
    for source in (s for sources in data.SOURCES.values() for s in sources):
        assert source.sha256 in text
    for cohort in tcga.COHORTS.values():
        assert cohort.patients_sha256 in text


def test_v2_checksums_equal_the_frozen_logs():
    for name in V2_NAMES:
        logs = sorted((RESULTS_DIR / "logs_v2" / name / "srbpso").glob("run_*.json"))
        assert len(logs) == 30
        assert {json.loads(p.read_text(encoding="utf-8"))["dataset_sha256"] for p in logs} \
            == {data.DATASET_SHA256[name]}


# ---- downloader ---------------------------------------------------------------------------------
CONTENT = bytes(range(256)) * 2000


class _Server:
    """Local HTTP server. ``cut`` = bytes sent per answer before the line drops; ``fail`` = first answers are 503."""

    def __init__(self, content=CONTENT, cut=None, ranges=True, fail=0, status=None, delay=0.0):
        self.requests: list[str | None] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                rng = self.headers.get("Range")
                outer.requests.append(rng)
                if status or len(outer.requests) <= fail:
                    self.send_error(status or 503)
                    return
                start = int(rng.split("=")[1].rstrip("-")) if rng and ranges else 0
                if start >= len(content):
                    self.send_error(416)
                    return
                body = content[start:]
                self.send_response(206 if rng and ranges else 200)
                if rng and ranges:
                    self.send_header("Content-Range", f"bytes {start}-{len(content) - 1}/{len(content)}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                time.sleep(delay)
                self.wfile.write(body[:cut])

            def log_message(self, *args):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}/file.mat"

    def __enter__(self):
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.http.shutdown()
        self.http.server_close()


def _fetch(server, folder, sha=_sha(CONTENT)):
    """data.fetch() from the local server, without the waiting time between attempts."""
    with mock.patch.object(data.time, "sleep"):
        return data.fetch(data.Source("file.mat", server.url, sha), folder)


@_in_tmp
def test_dropped_connections_are_resumed_not_restarted(tmp_path):
    with _Server(cut=100_000) as srv:
        path = _fetch(srv, tmp_path)
    assert path.read_bytes() == CONTENT
    assert srv.requests == [None] + [f"bytes={k * 100_000}-" for k in range(1, 6)]
    assert [p.name for p in tmp_path.iterdir()] == ["file.mat"]


@_in_tmp
def test_resumes_the_partial_file_of_an_earlier_process(tmp_path):
    (tmp_path / "file.mat.part").write_bytes(CONTENT[:1234])
    with _Server() as srv:
        assert _fetch(srv, tmp_path).read_bytes() == CONTENT
    assert srv.requests == ["bytes=1234-"]


@_in_tmp
def test_complete_partial_file_is_accepted(tmp_path):
    (tmp_path / "file.mat.part").write_bytes(CONTENT)
    with _Server() as srv:
        assert _fetch(srv, tmp_path).read_bytes() == CONTENT


@_in_tmp
def test_server_without_ranges_restarts_cleanly(tmp_path):
    (tmp_path / "file.mat.part").write_bytes(b"x" * 50)
    with _Server(ranges=False) as srv:
        assert _fetch(srv, tmp_path).read_bytes() == CONTENT


@_in_tmp
def test_temporary_server_errors_are_retried(tmp_path):
    with _Server(fail=2) as srv:
        assert _fetch(srv, tmp_path).read_bytes() == CONTENT
    assert len(srv.requests) == 3


@_in_tmp
def test_corrupt_partial_file_is_dropped_and_downloaded_again(tmp_path):
    (tmp_path / "file.mat.part").write_bytes(b"x" * 1234)
    with _Server() as srv:
        assert _fetch(srv, tmp_path).read_bytes() == CONTENT
    assert srv.requests == ["bytes=1234-", None]


@_in_tmp
def test_wrong_content_raises_and_leaves_nothing_behind(tmp_path):
    with _Server() as srv, _raises(data.ChecksumError, match="SHA-256"):
        _fetch(srv, tmp_path, sha="0" * 64)
    assert list(tmp_path.iterdir()) == []


@_in_tmp
def test_dead_link_gives_up_with_a_clear_error_and_keeps_the_part(tmp_path):
    (tmp_path / "file.mat.part").write_bytes(CONTENT[:10])
    with _Server(fail=10**6) as srv, _raises(ConnectionError, match="again.*continue"):
        _fetch(srv, tmp_path)
    assert len(srv.requests) == data.MAX_ATTEMPTS
    assert [p.name for p in tmp_path.iterdir()] == ["file.mat.part"]


@_in_tmp
def test_missing_page_is_not_retried(tmp_path):
    with _Server(status=404) as srv, _raises(ConnectionError, match="404"):
        _fetch(srv, tmp_path)
    assert len(srv.requests) == 1


@_in_tmp
def test_present_file_is_not_downloaded_again(tmp_path):
    (tmp_path / "file.mat").write_bytes(CONTENT)
    with _Server() as srv:
        _fetch(srv, tmp_path)
    assert srv.requests == []


@_in_tmp
def test_two_processes_download_a_file_once(tmp_path):
    code = ("import sys; from pathlib import Path; from common import data; "
            "print(data.fetch(data.Source('file.mat', *sys.argv[1:3]), Path(sys.argv[3])).stat().st_size)")
    with _Server(delay=1.5) as srv:
        args = [sys.executable, "-c", code, srv.url, _sha(CONTENT), str(tmp_path)]
        procs = [subprocess.Popen(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(2)]
        outs = [p.communicate(timeout=60) for p in procs]
    assert [int(out) for out, _ in outs] == [len(CONTENT)] * 2, outs
    assert srv.requests == [None] and [p.name for p in tmp_path.iterdir()] == ["file.mat"]


@_in_tmp
def test_lock_file_of_a_dead_process_blocks_nothing(tmp_path):
    (tmp_path / "file.mat.lock").write_bytes(b"0")
    with _Server() as srv:
        assert _fetch(srv, tmp_path).read_bytes() == CONTENT
    assert [p.name for p in tmp_path.iterdir()] == ["file.mat"]


@_in_tmp
def test_changed_file_is_refused_and_left_untouched(tmp_path):
    for name in ["colon", "TOX_171", "Carcinom", "TCGA_STAD"]:
        for source in data.SOURCES[name]:
            (tmp_path / source.filename).write_bytes(b"not the registered file")
        with _raises(data.ChecksumError, match="SHA-256"):
            data.load_dataset(name, data_dir=tmp_path)
        assert (tmp_path / data.SOURCES[name][0].filename).read_bytes() == b"not the registered file"


@_in_tmp
def test_missing_file_without_download_and_unknown_name(tmp_path):
    with _raises(FileNotFoundError):
        data.load_dataset("TCGA_UCEC", data_dir=tmp_path, auto_download=False)
    with _raises(ValueError, match="unknown dataset"):
        data.load_dataset("lymphoma", data_dir=tmp_path)


# ---- real microarray files ----------------------------------------------------------------------
def test_v2_datasets_load_exactly_as_before():
    for name in V2_NAMES:
        ds = _load_or_skip(name)
        mat = sio.loadmat(data.dataset_path(name))              # the v2 loader, line by line
        X = np.asarray(mat["X"], dtype=np.float64)
        labels, y = np.unique(np.asarray(mat["Y"]).ravel(), return_inverse=True)
        assert np.array_equal(ds.X, X) and np.array_equal(ds.y, y) and np.array_equal(ds.labels, labels)
        assert ds.X.dtype == X.dtype and ds.X.strides == X.strides and ds.y.dtype == np.int64
        assert ds.sha256 == data.DATASET_SHA256[name]
        assert ds.gene_ids is None and data.fold_genes(ds, np.arange(ds.n)) is None


def test_new_microarray_datasets_match_the_preregistration():
    for name, n, N, sizes in [
        ("TOX_171", 171, 5748, [45, 45, 39, 42]),
        ("SMK_CAN_187", 187, 19993, [90, 97]),
        ("Carcinom", 173, 9182, [25, 8, 26, 23, 12, 11, 7, 27, 6, 14, 14]),
    ]:
        ds = _load_or_skip(name)
        assert (ds.n, ds.N, np.bincount(ds.y).tolist()) == (n, N, sizes)
        assert np.unique(ds.X, axis=0).shape[0] == ds.n
        _check_splits(ds, k_in={4, 5} if name == "Carcinom" else {5})


def test_carcinom_drops_row_160_only():
    ds = _load_or_skip("Carcinom")
    raw = sio.loadmat(data.dataset_path("Carcinom"))
    keep = [i for i in range(174) if i != 159]
    assert np.array_equal(raw["X"][112], raw["X"][159])
    assert np.array_equal(ds.X, raw["X"][keep]) and np.array_equal(ds.labels[ds.y], raw["Y"].ravel()[keep])


def test_duplicate_removal_refuses_rows_that_differ():
    X, y = np.arange(12.0).reshape(4, 3), np.array([0, 1, 0, 1])
    with _raises(ValueError, match="not identical"):
        data._drop_duplicate("toy", X, y, kept=0, dropped=2)


def _check_splits(ds, k_in):
    seen = set()
    for q in range(1, 31):
        folds = outer_splits(ds.y, q)
        assert len(folds) == 5
        seen |= {len(inner_splits(ds.y[tr], q, 5)) for tr, _ in folds}
    assert seen == k_in


# ---- TCGA construction on synthetic files -------------------------------------------------------
GENES = [("ENSG1.1", "AAA", "protein_coding"), ("ENSG2.1", "LNC", "lncRNA"),
         ("ENSG3.1_PAR_Y", "PAR", "protein_coding"), ("ENSG4.1", "BBB", "protein_coding")]
COUNTS = {  # barcode -> counts in the row order ENSG4.1, ENSG2.1, ENSG1.1, ENSG3.1_PAR_Y
    "TCGA-BB-0002-01B": (9, 9, 9, 9),            # second primary sample of the patient: not used
    "TCGA-BB-0002-01A": (10, 70, 20, 0),
    "TCGA-AA-0001-01A": (0, 50, 25, 25),
    "TCGA-AA-0001-11A": (5, 5, 5, 5),            # normal tissue
    "TCGA-CC-0003-01A": (1, 1, 1, 1),            # excluded class
    "TCGA-DD-0004-01A": (1, 1, 1, 1),            # no label
}
SUBTYPES = {"TCGA-BB-0002-01": "GI.CIN", "TCGA-AA-0001-01": "GI.HM-indel",
            "TCGA-AA-0001-11": "GI.CIN", "TCGA-CC-0003-01": "GI.HM-SNV"}


def _toy_cohort(tmp_path, expected=None):
    paths = [tmp_path / n for n in ("expr.gz", "labels.gz", "gtf.gz")]
    with gzip.open(paths[0], "wt", encoding="utf-8") as fh:
        fh.write("\t".join(["Ensembl_ID", *COUNTS]) + "\n")
        for r, gene in enumerate(("ENSG4.1", "ENSG2.1", "ENSG1.1", "ENSG3.1_PAR_Y")):
            fh.write("\t".join([gene, *(repr(float(np.log2(c[r] + 1))) for c in COUNTS.values())]) + "\n")
    with gzip.open(paths[1], "wt", encoding="utf-8") as fh:
        fh.write("sampleID\tother\tSubtype_Selected\n")
        fh.writelines(f"{s}\tx\t{c}\n" for s, c in SUBTYPES.items())
    with gzip.open(paths[2], "wt", encoding="utf-8") as fh:
        fh.write("##comment\n")
        for gid, symbol, kind in GENES:
            for feature in ("gene", "transcript"):
                fh.write(f'chr1\tX\t{feature}\t1\t2\t.\t+\t.\tgene_id "{gid}"; gene_type "{kind}"; '
                         f'gene_name "{symbol}";\n')
    listing = "TCGA-AA-0001-01A\tMSI\nTCGA-BB-0002-01A\tCIN\n"
    cohort = tcga.Cohort(tcga.COHORTS["TCGA_STAD"].classes, expected or _sha(listing.encode()))
    return tcga.build_cohort(*paths, cohort)


@_in_tmp
def test_tcga_one_primary_sample_per_patient_sorted_with_class_mapping(tmp_path):
    c = _toy_cohort(tmp_path)
    assert c.samples == ("TCGA-AA-0001-01A", "TCGA-BB-0002-01A")
    assert c.labels.tolist() == ["CIN", "EBV", "GS", "MSI"] and c.y.tolist() == [3, 0]


@_in_tmp
def test_tcga_genes_and_library_size_over_all_rows(tmp_path):
    c = _toy_cohort(tmp_path)
    assert c.gene_ids.tolist() == ["ENSG4.1", "ENSG1.1"]          # file order, no lncRNA, no _PAR_Y
    assert c.gene_symbols.tolist() == ["BBB", "AAA"]
    cpm = np.array([[0, 25], [10, 20]]) / 100 * 1e6               # divided by the sum of all 4 rows
    assert np.allclose(c.X, np.log2(cpm + 1), rtol=1e-12) and c.X.flags.c_contiguous


@_in_tmp
def test_tcga_unexpected_patient_list_is_refused(tmp_path):
    with _raises(ValueError, match="patient list"):
        _toy_cohort(tmp_path, expected="0" * 64)


# ---- low-expression filter ----------------------------------------------------------------------
def test_expression_filter_threshold_is_inclusive():
    cpm = np.zeros((20, 4))
    cpm[:2, 0] = 1.0                 # exactly 10% of the samples at exactly CPM 1: kept
    cpm[:1, 1] = 1e6                 # 5%: dropped
    cpm[:, 2] = 0.999                # below 1 everywhere: dropped
    cpm[:, 3] = 3.0
    assert tcga.expressed_genes(np.log2(cpm + 1)).tolist() == [0, 3]
    assert tcga.expressed_genes(np.log2(cpm[:19] + 1)).tolist() == [0, 3]     # 2 of 19 >= 10%
    assert tcga.expressed_genes(np.log2(np.vstack([cpm, cpm[5:6]]) + 1)).tolist() == [3]  # 2 of 21


def test_fold_genes_never_looks_at_the_outer_test_fold():
    rng = np.random.default_rng(0)
    X = rng.exponential(0.5, size=(40, 200))
    ds = data.Dataset("toy", X, np.arange(40) % 2, np.array([0, 1]), "", low_expression_filter=True)
    tr, te = outer_splits(ds.y, 1)[0]
    before = data.fold_genes(ds, tr)
    X_changed = X.copy()
    X_changed[te] = 50.0
    changed = data.Dataset("toy", X_changed, ds.y, ds.labels, "", low_expression_filter=True)
    assert 0 < before.size < 200
    assert np.array_equal(before, data.fold_genes(changed, tr))


def test_real_tcga_cohorts_match_the_preregistration():
    for name, n, sizes in [
        ("TCGA_STAD", 373, {"CIN": 222, "EBV": 30, "GS": 49, "MSI": 72}),
        ("TCGA_UCEC", 507, {"CN_HIGH": 160, "CN_LOW": 144, "MSI": 124, "POLE": 79}),
    ]:
        ds = _load_or_skip(name)
        assert ds.X.shape == (n, 19944) and dict(zip(ds.labels.tolist(), np.bincount(ds.y).tolist())) == sizes
        assert ds.sha256 == data.DATASET_SHA256[name]
        assert len({s[:12] for s in ds.samples}) == n and list(ds.samples) == sorted(ds.samples)
        assert len(ds.gene_ids) == len(set(ds.gene_ids)) == len(ds.gene_symbols) == ds.N
        assert not any("_PAR_Y" in g for g in ds.gene_ids) and "TP53" in ds.gene_symbols
        kept = [data.fold_genes(ds, tr).size for tr, _ in outer_splits(ds.y, 1)]
        assert all(15_000 < k < 16_000 for k in kept)
        _check_splits(ds, k_in={5})


# ---- memory-bounded ReliefF ---------------------------------------------------------------------
def _v2_manhattan(Xs, chunk=256):
    """Distance step of campaign v2, copied from the tag campaign-v2-final."""
    n, N = Xs.shape
    D = np.zeros((n, n))
    for a in range(0, N, chunk):
        B = Xs[:, a:a + chunk]
        D += np.abs(B[:, None, :] - B[None, :, :]).sum(axis=2)
    return D


def _v2_relieff(X, y, n_classes, k=10):
    """relieff() of campaign v2, copied from the tag campaign-v2-final."""
    y = np.asarray(y)
    n, N = X.shape
    X = np.asarray(X, dtype=float)
    lo, hi = X.min(axis=0), X.max(axis=0)
    rng = hi - lo
    rng = np.where(rng == 0, 1.0, rng)
    Xs = (X - lo) / rng
    D = _v2_manhattan(Xs)
    prior = np.bincount(y, minlength=n_classes) / n
    order = np.argsort(D, axis=1, kind="stable")
    W = np.zeros(N)
    for i in range(n):
        nbrs = order[i][order[i] != i]
        yi = y[i]
        hits = nbrs[y[nbrs] == yi][:k]
        if hits.size:
            W -= np.abs(Xs[hits] - Xs[i]).mean(axis=0) / n
        for c in range(n_classes):
            if c == yi or prior[c] == 0:
                continue
            miss = nbrs[y[nbrs] == c][:k]
            if miss.size:
                W += prior[c] / (1.0 - prior[yi]) * np.abs(Xs[miss] - Xs[i]).mean(axis=0) / n
    return W


def test_relieff_is_bit_identical_on_every_v2_dataset():
    for name in V2_NAMES:
        ds = _load_or_skip(name)
        # The file is stored column-major and a fold is row-major; NumPy sums the two in a different order.
        # Test the distances as well as the weights: the weights only depend on the order of the distances.
        for X, y in ((ds.X, ds.y), *((ds.X[tr], ds.y[tr]) for tr, _ in outer_splits(ds.y, 1)[:2])):
            Xs = relief._scaled(X)
            assert relief._manhattan(Xs).tobytes() == _v2_manhattan(Xs).tobytes()
            assert relief.relieff(X, y, ds.C).tobytes() == _v2_relieff(X, y, ds.C).tobytes()


def test_block_size_does_not_change_the_distances():
    for order, budget in [(o, b) for o in "CF" for b in (1, 200_000, 1 << 30)]:
        Xs = np.asarray(np.random.default_rng(0).random((37, 600)), order=order)
        assert relief._manhattan(Xs, max_bytes=budget).tobytes() == _v2_manhattan(Xs).tobytes()


def test_relieff_leaves_its_input_unchanged():
    X = np.random.default_rng(0).random((30, 50))
    before = X.copy()
    relief.relieff(X, np.arange(30) % 2, 2)
    assert np.array_equal(X, before)


def test_distance_memory_stays_within_the_budget():
    Xs = np.random.default_rng(0).random((300, 512))        # v2 needed 2 x 300 x 300 x 256 x 8 = 369 MB
    tracemalloc.start()
    relief._manhattan(Xs)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < relief.BLOCK_BYTES + 4 * 300 * 300 * 8


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok", name, flush=True)
            except unittest.SkipTest as reason:
                print("SKIPPED", name, reason, flush=True)
