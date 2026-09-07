#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TCGA-BRCA data helpers for rebuilt Experiment C (r=1 edge spaces).

No clinical label is needed to load/standardize the expression panel.
The experiment drivers fit/freeze the label-blind edge maps first and load ER
labels only afterwards.
"""
from __future__ import annotations

import hashlib
import ssl
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import gene_module_conemala_core as core

Array = np.ndarray

XENA_BRCA_URL = "https://tcga.xenahubs.net/download/TCGA.BRCA.sampleMap/HiSeqV2.gz"
CLINICAL_URLS = (
    "https://tcga.xenahubs.net/download/TCGA.BRCA.sampleMap/BRCA_clinicalMatrix.gz",
    "https://tcga.xenahubs.net/download/TCGA.BRCA.sampleMap/BRCA_clinicalMatrix",
)
ALIASES: Dict[str, Sequence[str]] = {
    "PKM": ("PKM2", "PKM1"),
    "MAPK1": ("ERK2", "PRKM1"),
    "EZH2": ("KMT6", "KMT6A"),
    "HDAC1": ("RPD3",),
    "CD8A": ("CD8",),
}
PRIMARY_TUMOR_CODE = "01"
ER_FEATURE_CANDIDATES = ("ER_Status_nature2012", "ER_Status", "ER status")


@dataclass
class TCGAPanel:
    y: Array
    raw_expression: Array
    sample_ids: List[str]
    patient_ids: List[str]
    gene_mean: Array
    gene_sd: Array
    selected_n: int
    eligible_primary_samples: int
    eligible_unique_patients: int
    source_path: str
    source_sha256: str

    @property
    def p(self) -> int:
        return int(self.y.shape[1])


def sha256_file(path: Path, chunk_size: int = 2**20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def hash_array(x: Array) -> str:
    a = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
    h = hashlib.sha256()
    h.update(str(a.shape).encode("utf-8"))
    h.update(a.tobytes())
    return h.hexdigest()


def _download(urls: Sequence[str], destination: Path, verify_ssl: bool, min_bytes: int) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > min_bytes:
        print(f"[cache] {destination} ({destination.stat().st_size / 1e6:.2f} MB)")
        return destination

    context = None if verify_ssl else ssl._create_unverified_context()
    last_error: Optional[Exception] = None
    for url in urls:
        try:
            print(f"[download] {url}")
            with urllib.request.urlopen(url, context=context) as response:
                with destination.open("wb") as handle:
                    while True:
                        chunk = response.read(2**20)
                        if not chunk:
                            break
                        handle.write(chunk)
            if destination.stat().st_size <= min_bytes:
                raise RuntimeError("downloaded file is unexpectedly small")
            print(f"[saved] {destination} ({destination.stat().st_size / 1e6:.2f} MB)")
            return destination
        except Exception as exc:
            last_error = exc
            destination.unlink(missing_ok=True)
            print(f"[download failed] {type(exc).__name__}: {exc}")
    raise RuntimeError(f"Could not download {destination}") from last_error


def ensure_expression_file(repo_root: Path, path: Optional[str]=None, verify_ssl: bool=True) -> Path:
    target = (
        Path(path).expanduser().resolve()
        if path else (Path(repo_root)/"data"/"cache"/"TCGA.BRCA.HiSeqV2.gz").resolve()
    )
    return _download((XENA_BRCA_URL,), target, verify_ssl, 1_000_000)


def ensure_clinical_file(repo_root: Path, path: Optional[str]=None, verify_ssl: bool=True) -> Path:
    target = (
        Path(path).expanduser().resolve()
        if path else (Path(repo_root)/"data"/"cache"/"TCGA.BRCA.BRCA_clinicalMatrix").resolve()
    )
    return _download(CLINICAL_URLS, target, verify_ssl, 1000)


def tcga_sample_type(barcode: str) -> str:
    parts = str(barcode).split("-")
    return parts[3][:2] if len(parts) >= 4 else "NA"


def tcga_patient_id(barcode: str) -> str:
    parts = str(barcode).split("-")
    return "-".join(parts[:3]) if len(parts) >= 3 else str(barcode)


def resolve_gene_rows(row_index: Iterable[str]) -> Dict[str,str]:
    present = set(map(str,row_index))
    out: Dict[str,str] = {}
    for gene in core.GENES:
        if gene in present:
            out[gene] = gene
            continue
        hit = next((a for a in ALIASES.get(gene,()) if a in present), None)
        if hit is None:
            raise KeyError(f"Missing gene {gene!r}; tried aliases {list(ALIASES.get(gene,()))}")
        print(f"[alias] {gene} <- {hit}")
        out[gene] = hit
    return out


def load_primary_panel(expression_path: Path) -> TCGAPanel:
    path = Path(expression_path)
    print(f"[read expression] {path}")
    expr = pd.read_csv(path, sep="\t", index_col=0)
    expr.index = expr.index.astype(str)
    expr.columns = expr.columns.astype(str)

    resolved = resolve_gene_rows(expr.index)
    panel = expr.loc[[resolved[g] for g in core.GENES]].copy()
    panel.index = list(core.GENES)
    panel = panel.T.apply(pd.to_numeric, errors="coerce").dropna(axis=0, how="any")

    sample_type = pd.Series([tcga_sample_type(x) for x in panel.index], index=panel.index)
    panel = panel.loc[sample_type == PRIMARY_TUMOR_CODE].copy()
    eligible_primary = int(len(panel))

    panel = panel.sort_index()
    patients = pd.Series([tcga_patient_id(x) for x in panel.index], index=panel.index)
    keep = ~patients.duplicated(keep="first")
    panel = panel.loc[keep].copy()
    patients = patients.loc[panel.index]
    eligible_unique = int(patients.nunique())

    raw = panel.to_numpy(float)
    mean = raw.mean(axis=0)
    sd = raw.std(axis=0, ddof=1)
    if np.any((~np.isfinite(sd)) | (sd <= 1e-12)):
        raise RuntimeError("Nonfinite or near-constant gene in the 15-gene panel.")
    y = (raw - mean) / sd

    print(
        f"[tcga-brca] primary={eligible_primary}, unique patients={eligible_unique}, "
        f"n={len(panel)}, p={y.shape[1]}"
    )
    print(
        f"[normalization] max|mean|={np.max(np.abs(y.mean(0))):.2e}, "
        f"sample sd range=[{y.std(0,ddof=1).min():.3f},{y.std(0,ddof=1).max():.3f}]"
    )
    return TCGAPanel(
        y=np.asarray(y,float),
        raw_expression=np.asarray(raw,float),
        sample_ids=list(map(str,panel.index)),
        patient_ids=list(map(str,patients.to_numpy())),
        gene_mean=np.asarray(mean,float),
        gene_sd=np.asarray(sd,float),
        selected_n=int(len(panel)),
        eligible_primary_samples=eligible_primary,
        eligible_unique_patients=eligible_unique,
        source_path=str(path.resolve()),
        source_sha256=sha256_file(path),
    )


def _is_gzip(path: Path) -> bool:
    with Path(path).open("rb") as f:
        return f.read(2) == b"\x1f\x8b"


def _read_tsv_auto(path: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(
        path, sep="\t",
        compression="gzip" if _is_gzip(path) else None,
        low_memory=False, **kwargs
    )


def _find_feature_name(
    candidates: Sequence[str],
    labels: Iterable[str],
    fallback_keyword: Optional[str]=None,
) -> Optional[str]:
    labels = list(map(str,labels))
    exact = {x.lower():x for x in labels}
    for c in candidates:
        if c.lower() in exact:
            return exact[c.lower()]
    if fallback_keyword:
        fuzzy = [x for x in labels if fallback_keyword.lower() in x.lower()]
        if fuzzy:
            fuzzy.sort(key=lambda s:(len(s),s))
            return fuzzy[0]
    return None


def load_clinical_feature(
    path: Path,
    candidates: Sequence[str],
    fallback_keyword: str,
) -> Tuple[pd.Series,str,str]:
    df = _read_tsv_auto(Path(path), dtype=str, index_col=0)
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)

    feature = _find_feature_name(candidates, df.index, fallback_keyword)
    if feature is not None:
        s = df.loc[feature].copy()
        s.index = s.index.astype(str)
        return s.astype("string"), feature, "features_by_rows"

    feature = _find_feature_name(candidates, df.columns, fallback_keyword)
    if feature is not None:
        s = df[feature].copy()
        s.index = s.index.astype(str)
        return s.astype("string"), feature, "samples_by_rows"

    raise KeyError(
        f"Could not find any feature matching {list(candidates)} "
        f"or keyword {fallback_keyword!r} in {path}."
    )


def normalize_missing(value: object) -> Optional[str]:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.lower() in {
        "na","n/a","nan","none","null","[not available]",
        "[not applicable]","not available","unknown",
    }:
        return None
    return text


def normalize_er_label(value: object) -> Optional[str]:
    text = normalize_missing(value)
    if text is None:
        return None
    low = text.lower().strip()
    if low in {"positive","pos","er+","er positive","1","yes"}:
        return "ER-positive"
    if low in {"negative","neg","er-","er negative","0","no"}:
        return "ER-negative"
    if "positive" in low and "negative" not in low:
        return "ER-positive"
    if "negative" in low:
        return "ER-negative"
    return None


def patient_id_from_any_tcga_id(identifier: str) -> str:
    parts = str(identifier).split("-")
    if len(parts) >= 3 and parts[0].upper()=="TCGA":
        return "-".join(parts[:3])
    return str(identifier)


def align_clinical_series_to_panel(
    feature_series: pd.Series,
    panel_sample_ids: Sequence[str],
    panel_patient_ids: Sequence[str],
) -> List[Optional[str]]:
    exact: Dict[str,object] = {}
    patient_values: Dict[str,List[object]] = {}
    for idx,value in feature_series.items():
        key = str(idx)
        exact[key] = value
        patient = patient_id_from_any_tcga_id(key)
        patient_values.setdefault(patient,[]).append(value)

    patient_lookup: Dict[str,object] = {}
    for patient,values in patient_values.items():
        cleaned = [normalize_missing(v) for v in values]
        cleaned = [v for v in cleaned if v is not None]
        if cleaned:
            patient_lookup[patient] = pd.Series(cleaned).value_counts().index[0]

    out: List[Optional[str]] = []
    for sample,patient in zip(panel_sample_ids,panel_patient_ids):
        if sample in exact and normalize_missing(exact[sample]) is not None:
            out.append(str(exact[sample]))
        elif patient in exact and normalize_missing(exact[patient]) is not None:
            out.append(str(exact[patient]))
        elif patient in patient_lookup:
            out.append(str(patient_lookup[patient]))
        else:
            out.append(None)
    return out


def er_assignments(panel: TCGAPanel, clinical_path: Path) -> Tuple[pd.DataFrame,dict]:
    # This is the same narrow fallback and patient-alignment logic used in the
    # previously validated Experiment-C clinical parser.
    series, feature, orientation = load_clinical_feature(
        clinical_path, ER_FEATURE_CANDIDATES, fallback_keyword="er_status"
    )
    raw = align_clinical_series_to_panel(series, panel.sample_ids, panel.patient_ids)
    labels = [normalize_er_label(x) for x in raw]
    df = pd.DataFrame({
        "row_index": np.arange(panel.selected_n,dtype=int),
        "sample_id": panel.sample_ids,
        "patient_id": panel.patient_ids,
        "er_raw": raw,
        "er_context": labels,
    })
    counts = df["er_context"].value_counts(dropna=False).to_dict()
    print(
        f"[ER labels] feature={feature!r}, orientation={orientation}, "
        f"ER-={(df.er_context=='ER-negative').sum()}, "
        f"ER+={(df.er_context=='ER-positive').sum()}, "
        f"missing={df.er_context.isna().sum()}"
    )
    meta = {
        "clinical_path": str(Path(clinical_path).resolve()),
        "clinical_sha256": sha256_file(Path(clinical_path)),
        "er_feature": feature,
        "orientation": orientation,
        "counts": {str(k):int(v) for k,v in counts.items()},
    }
    return df, meta
