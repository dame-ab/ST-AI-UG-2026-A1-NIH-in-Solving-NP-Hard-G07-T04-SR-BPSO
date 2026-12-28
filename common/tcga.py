"""TCGA RNA-seq cohorts of campaign v3 (PREREGISTRATION_v3.md section 5, drafting choice C20).

``build_cohort`` turns three public files (UCSC Xena STAR counts, TCGA molecular subtypes, GENCODE
release 36) into one expression matrix with one primary tumour per patient. It only reads local
files; ``common/data.py`` downloads and verifies them. ``expressed_genes`` is the label-free
low-expression filter; it must only ever see the outer-training rows (see ``common.data.fold_genes``).
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LABEL_COLUMN = "Subtype_Selected"
PRIMARY_TUMOUR = "01"
MIN_CPM = 1.0                  # a gene counts as expressed in a sample from this CPM on ...
MIN_SAMPLE_PERCENT = 10        # ... and must be expressed in at least this share of the samples


@dataclass(frozen=True)
class Cohort:
    """Pre-registered definition of one cohort."""

    classes: dict[str, str]    # value of LABEL_COLUMN -> class name; any other value is excluded
    patients_sha256: str       # checksum of the lines "barcode<TAB>class", one per kept patient


COHORTS = {
    "TCGA_STAD": Cohort(
        {"GI.CIN": "CIN", "GI.EBV": "EBV", "GI.GS": "GS", "GI.HM-indel": "MSI"},
        "d481b22c04b6c246c002be6520788a060fff85a51a69877f0fd5b68a12358a62"),
    "TCGA_UCEC": Cohort(
        {"UCEC.CN_HIGH": "CN_HIGH", "UCEC.CN_LOW": "CN_LOW", "UCEC.MSI": "MSI", "UCEC.POLE": "POLE"},
        "a9e25f81f780fa7a0d78eff0ead1f3a5d2e5dc240960f7c26b91642cfeb18dbb"),
}


@dataclass(frozen=True)
class CohortData:
    """Expression matrix of a cohort with its patients and genes."""

    X: np.ndarray              # (patients, genes) log2(CPM + 1), row-major
    y: np.ndarray              # class index into ``labels``
    labels: np.ndarray         # class names in alphabetical order
    samples: tuple[str, ...]   # TCGA barcode of every row
    gene_ids: np.ndarray       # versioned Ensembl ID of every column
    gene_symbols: np.ndarray   # GENCODE gene name of every column


def _protein_coding_genes(gtf: Path) -> dict[str, str]:
    """Ensembl ID -> symbol of the protein-coding genes, without the ``_PAR_Y`` copies."""
    genes = {}
    with gzip.open(gtf, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            fields = line.split("\t", 8)
            if fields[2] != "gene":
                continue
            attributes = dict(re.findall(r'(\w+) "([^"]*)"', fields[8]))
            if attributes["gene_type"] == "protein_coding" and not attributes["gene_id"].endswith("_PAR_Y"):
                genes[attributes["gene_id"]] = attributes["gene_name"]
    return genes


def _pick_patients(barcodes: list[str], subtypes: dict[str, str], classes: dict[str, str]) -> list[tuple[str, str]]:
    """One ``(barcode, class)`` per patient: the alphabetically first labelled primary tumour."""
    picked: dict[str, tuple[str, str]] = {}
    for barcode in sorted(barcodes):
        subtype = subtypes.get(barcode[:15])
        if barcode[13:15] == PRIMARY_TUMOUR and subtype in classes:
            picked.setdefault(barcode[:12], (barcode, classes[subtype]))
    return [picked[patient] for patient in sorted(picked)]


def _read_expression(fh, columns: list[int], genes: dict[str, str]) -> tuple[np.ndarray, list[str]]:
    """log2(CPM + 1) of ``genes`` in file order; the library size sums *all* rows of the file."""
    library = np.zeros(len(columns))
    rows, gene_ids = [], []
    for line in fh:
        fields = line.rstrip("\n").split("\t")
        counts = np.exp2(np.array([float(fields[j]) for j in columns])) - 1.0
        library += counts
        if fields[0] in genes:
            gene_ids.append(fields[0])
            rows.append(counts)
    X = np.empty((len(columns), len(rows)))
    for j, counts in enumerate(rows):
        X[:, j] = np.log2(counts / library * 1e6 + 1.0)
    return X, gene_ids


def build_cohort(expression: Path, subtypes: Path, gtf: Path, cohort: Cohort) -> CohortData:
    """Build one cohort exactly as pre-registered.

    Args:
        expression: Xena ``star_counts.tsv.gz``, values log2(count + 1), genes in rows.
        subtypes: Pan-Cancer Atlas table with ``sampleID`` and ``Subtype_Selected``.
        gtf: GENCODE release 36 annotation.
        cohort: class mapping and expected patient list.

    Raises:
        ValueError: if the patients or classes differ from the pre-registered list, or a value is
            not finite.
    """
    with gzip.open(subtypes, "rt", encoding="utf-8", newline="") as fh:
        subtype_of = {r["sampleID"]: r[LABEL_COLUMN] for r in csv.DictReader(fh, delimiter="\t")}
    genes = _protein_coding_genes(gtf)
    with gzip.open(expression, "rt", encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        patients = _pick_patients(header[1:], subtype_of, cohort.classes)
        listing = "".join(f"{barcode}\t{name}\n" for barcode, name in patients)
        if hashlib.sha256(listing.encode()).hexdigest() != cohort.patients_sha256:
            raise ValueError(f"{expression}: the patient list differs from the pre-registered one")
        column = {barcode: j for j, barcode in enumerate(header)}
        X, gene_ids = _read_expression(fh, [column[barcode] for barcode, _ in patients], genes)
    if not np.isfinite(X).all():
        raise ValueError(f"{expression}: non-finite values present")
    labels = np.array(sorted(cohort.classes.values()))
    return CohortData(X=X, y=np.searchsorted(labels, [name for _, name in patients]).astype(np.int64),
                      labels=labels, samples=tuple(barcode for barcode, _ in patients),
                      gene_ids=np.array(gene_ids), gene_symbols=np.array([genes[g] for g in gene_ids]))


def expressed_genes(X_tr: np.ndarray) -> np.ndarray:
    """Sorted indices of the genes with CPM >= 1 in at least 10% of the rows of ``X_tr``.

    ``X_tr`` holds log2(CPM + 1) of the outer-training samples only. No labels are used.
    """
    n_expressed = (X_tr >= np.log2(MIN_CPM + 1.0)).sum(axis=0)
    return np.flatnonzero(n_expressed * 100 >= MIN_SAMPLE_PERCENT * X_tr.shape[0])
