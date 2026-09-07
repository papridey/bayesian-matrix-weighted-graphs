#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_experiment_D_v3_meteostat_ood_conformal.py
==============================================
Experiment D v3: validation-selected block-conformal OOD detection for
Meteostat Experiment B.

This script DOES NOT refit ConeMALA and DOES NOT tune anything on the final
OOD test period. It reuses Experiment B's exact preprocessing and the saved
posterior mean for `global_train_anomaly`, then adds an OOD-specific
chronological split and a validation-only operating-point selection.

OOD-specific chronology
------------------------
The exact Experiment-B training prefix is kept unchanged. Complete calendar

days after training are split chronologically into:

    conformal calibration | OOD validation | final OOD test

with default fractions 3/8, 2/8, 3/8 of the post-training complete days.
For 365 days of 3-hour Meteostat fields and a 60% Experiment-B training
prefix, this is approximately 55 / 36 / 55 post-training days.

Independent OOD label
---------------------
A field is context-novel when its squared standardized anomaly-feature
distance to its assigned training-fitted anomaly-regime center exceeds that
regime's training 95th percentile. A day is labelled OOD when at least 25%
of its fields are context-novel. These labels never use graph energy,
conformal p-values, or the batch statistic.

Structural nonconformity
------------------------
For each 3-hour anomaly field, compute posterior-mean anomaly graph energy and
normalize it using training-only robust season/regime references. Four
prespecified daily batch statistics are compared:

    max       : maximum field score in the day
    mean      : mean field score in the day
    q75       : 75th percentile of field scores in the day
    top2_mean : mean of the two largest field scores in the day

Selection rule (validation only)
--------------------------------
For each batch statistic, search the finite set of attainable split-conformal
alarm levels induced by the clean-ID calibration sample,

    alpha_k = k / (N_cal + 1),  k = 1,...,N_cal,

plus alpha = 0 as a no-alarm feasibility baseline. For every candidate:

  1. conformal calibration uses ONLY clean-ID calibration days;
  2. compute validation conformal p-values;
  3. compute empirical validation TPR and ID FPR;
  4. solve directly

         maximize validation TPR
         subject to validation ID FPR <= 0.05.

Deterministic tie-breaks are, in order:
  lower validation FPR, higher validation AUPRC, higher validation AUROC,
  lower alpha, then the fixed statistic order top2_mean > mean > q75 > max.

Because alpha=0 is included, the constrained problem is always feasible; if
no positive alpha satisfies the FPR bound, the selected operating point is the
no-alarm baseline and this is reported explicitly.

After that choice is locked, the final test period is evaluated ONCE using
only the selected batch statistic and selected alpha. AUROC/AUPRC are computed
from the selected continuous batch score and therefore do not depend on alpha.

Recommended run
---------------
python3 -u experiments/meteostat/run_experiment_D_v3_meteostat_ood_conformal.py \
  --experiment-b-results results/experiment_B/meteostat_context_geometry_paper \
  --output-dir results/experiment_D/meteostat_ood_conformal_v3
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

Array = np.ndarray

BUILD_ID = "D3_BUDGETED_ROBUST_STATS_SENSITIVITY_20260828_R4"


# =============================================================================
# Repository / Experiment-B import
# =============================================================================


def find_repo_root(start: Path) -> Path:
    start = start.resolve()
    for candidate in (start, *start.parents):
        if (
            candidate / "src" / "gene_module_conemala_core.py"
        ).exists() and (
            candidate
            / "experiments"
            / "meteostat"
            / "run_experiment_B_meteostat_context_geometry.py"
        ).exists():
            return candidate
    raise FileNotFoundError(
        "Could not find the gene_module_posterior_geometry repository root."
    )


def import_experiment_b(repo_root: Path):
    path = (
        repo_root
        / "experiments"
        / "meteostat"
        / "run_experiment_B_meteostat_context_geometry.py"
    )
    spec = importlib.util.spec_from_file_location(
        "experiment_b_meteostat_context_geometry", str(path)
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def json_safe(value):
    """Recursively convert NumPy/pandas/path objects to JSON-native types."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [json_safe(v) for v in value.tolist()]

    # np.generic covers np.bool_, np.integer, np.floating, np.str_, etc.
    # The previous version handled only integer/floating scalars, so an
    # np.bool_ from pandas/NumPy reached json.dump and triggered the error.
    if isinstance(value, np.generic):
        return json_safe(value.item())

    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is pd.NA:
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(dict(payload)), handle, indent=2)


# =============================================================================
# Reuse exact Experiment-B configuration and posterior mean
# =============================================================================


def load_experiment_b_config(B, result_dir: Path):
    path = result_dir / "experiment_config.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Experiment D v3 must reuse the exact "
            "Experiment-B configuration."
        )
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if "practical_deltas" in raw:
        raw["practical_deltas"] = tuple(raw["practical_deltas"])
    return B.ExperimentBConfig(**raw)


def resolve_csv_path(
    repo_root: Path,
    config_csv: str,
    cli_csv: str | None,
) -> Path:
    path = Path(cli_csv) if cli_csv is not None else Path(config_csv)
    if not path.is_absolute():
        path = repo_root / path
    if not path.exists():
        raise FileNotFoundError(
            f"Meteostat CSV not found: {path}\n"
            "Supply --csv only if the path stored by Experiment B moved."
        )
    return path


def load_anomaly_mean_weight(result_dir: Path) -> Tuple[Array, Path]:
    preferred = (
        result_dir
        / "contexts"
        / "global_train_anomaly"
        / "posterior_draw_subset.npz"
    )
    candidates: List[Path] = []
    if preferred.exists():
        candidates.append(preferred)

    for path in result_dir.rglob("*.npz"):
        if path not in candidates and "global_train_anomaly" in str(path):
            candidates.append(path)

    for path in result_dir.rglob("posterior_mean_geometries.npz"):
        if path not in candidates:
            candidates.append(path)

    for path in candidates:
        try:
            with np.load(path) as saved:
                if "mean_weight" in saved:
                    value = np.asarray(saved["mean_weight"], dtype=float)
                    if value.ndim == 3:
                        return value, path
                key = "global_train_anomaly__mean_weight"
                if key in saved:
                    value = np.asarray(saved[key], dtype=float)
                    if value.ndim == 3:
                        return value, path
        except Exception:
            continue

    raise FileNotFoundError(
        "Could not locate the saved global_train_anomaly posterior mean under "
        f"{result_dir}."
    )


# =============================================================================
# OOD label: training-regime feature novelty, independent of graph energy
# =============================================================================


def regime_novelty(
    B,
    features: Array,
    train_end: int,
    n_regimes: int,
    seed: int,
    novelty_quantile: float,
) -> Tuple[Array, Array, Dict[int, float], object, Array]:
    model = B.fit_kmeans_regimes(
        np.asarray(features[:train_end], dtype=float),
        n_regimes,
        seed,
    )
    labels = np.asarray(model.transform(features), dtype=int)

    z = (
        np.asarray(features, dtype=float) - model.feature_mean
    ) / model.feature_std
    ordered_centers = np.asarray(model.centers, dtype=float)[model.label_order]
    distance2 = np.sum((z - ordered_centers[labels]) ** 2, axis=1)

    global_threshold = float(
        np.quantile(distance2[:train_end], novelty_quantile)
    )
    thresholds: Dict[int, float] = {}
    for regime in range(n_regimes):
        idx = np.where(labels[:train_end] == regime)[0]
        if len(idx) >= 20:
            thresholds[regime] = float(
                np.quantile(distance2[idx], novelty_quantile)
            )
        else:
            thresholds[regime] = global_threshold

    field_ood = np.asarray(
        [
            bool(distance2[t] > thresholds[int(labels[t])])
            for t in range(len(distance2))
        ],
        dtype=bool,
    )
    return labels, distance2, thresholds, model, field_ood


# =============================================================================
# Graph energy and training-only robust normalization
# =============================================================================


def graph_energy(
    fields: Array,
    edges: Sequence[Tuple[int, int]],
    mean_weight: Array,
) -> Array:
    y = np.asarray(fields, dtype=float)
    weights = np.asarray(mean_weight, dtype=float)
    if len(weights) != len(edges):
        raise ValueError(
            f"Mean-weight edge count {len(weights)} != graph edge count {len(edges)}"
        )

    out = np.zeros(len(y), dtype=float)
    for e, (i, j) in enumerate(edges):
        delta = y[:, i, :] - y[:, j, :]
        out += np.einsum(
            "ti,ij,tj->t",
            delta,
            weights[e],
            delta,
            optimize=True,
        )
    return out


def robust_location_scale(values: Array) -> Tuple[float, float]:
    x = np.asarray(values, dtype=float)
    median = float(np.median(x))
    mad = float(np.median(np.abs(x - median)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 1e-8:
        std = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
        scale = std if np.isfinite(std) and std > 1e-8 else 1.0
    return median, scale


def normalized_graph_energy_score(
    energy: Array,
    seasons: Array,
    regimes: Array,
    train_end: int,
    minimum_reference: int,
) -> Tuple[Array, Array, pd.DataFrame]:
    """Training-only robust z-score with prospective fallback hierarchy."""
    energy = np.asarray(energy, dtype=float)
    seasons = np.asarray(seasons, dtype=object)
    season_str = seasons.astype(str)
    regimes = np.asarray(regimes, dtype=int)
    train_mask = np.arange(len(energy)) < train_end

    global_idx = np.where(train_mask)[0]
    global_loc, global_scale = robust_location_scale(energy[global_idx])

    joint: Dict[Tuple[str, int], Tuple[float, float, int]] = {}
    by_regime: Dict[int, Tuple[float, float, int]] = {}
    by_season: Dict[str, Tuple[float, float, int]] = {}

    for regime in sorted(np.unique(regimes[:train_end])):
        idx = np.where(train_mask & (regimes == regime))[0]
        if len(idx) >= minimum_reference:
            loc, scale = robust_location_scale(energy[idx])
            by_regime[int(regime)] = (loc, scale, len(idx))

    for season in sorted(set(season_str[:train_end])):
        idx = np.where(train_mask & (season_str == season))[0]
        if len(idx) >= minimum_reference:
            loc, scale = robust_location_scale(energy[idx])
            by_season[season] = (loc, scale, len(idx))

    for season in sorted(set(season_str[:train_end])):
        for regime in sorted(np.unique(regimes[:train_end])):
            idx = np.where(
                train_mask
                & (season_str == season)
                & (regimes == regime)
            )[0]
            if len(idx) >= minimum_reference:
                loc, scale = robust_location_scale(energy[idx])
                joint[(season, int(regime))] = (loc, scale, len(idx))

    score = np.empty(len(energy), dtype=float)
    source = np.empty(len(energy), dtype=object)

    for t in range(len(energy)):
        season = season_str[t]
        regime = int(regimes[t])
        if (season, regime) in joint:
            loc, scale, _ = joint[(season, regime)]
            src = "season_regime_training"
        elif regime in by_regime:
            loc, scale, _ = by_regime[regime]
            src = "regime_training_fallback"
        elif season in by_season:
            loc, scale, _ = by_season[season]
            src = "season_training_fallback"
        else:
            loc, scale = global_loc, global_scale
            src = "global_training_fallback"
        score[t] = (energy[t] - loc) / scale
        source[t] = src

    reference_rows = []
    for (season, regime), (loc, scale, count) in joint.items():
        reference_rows.append(
            {
                "reference": "season_regime_training",
                "season": season,
                "regime": regime,
                "n_reference": count,
                "median_energy": loc,
                "robust_scale": scale,
            }
        )
    for regime, (loc, scale, count) in by_regime.items():
        reference_rows.append(
            {
                "reference": "regime_training",
                "season": "",
                "regime": regime,
                "n_reference": count,
                "median_energy": loc,
                "robust_scale": scale,
            }
        )
    for season, (loc, scale, count) in by_season.items():
        reference_rows.append(
            {
                "reference": "season_training",
                "season": season,
                "regime": "",
                "n_reference": count,
                "median_energy": loc,
                "robust_scale": scale,
            }
        )
    reference_rows.append(
        {
            "reference": "global_training",
            "season": "",
            "regime": "",
            "n_reference": len(global_idx),
            "median_energy": global_loc,
            "robust_scale": global_scale,
        }
    )
    return score, source, pd.DataFrame(reference_rows)


# =============================================================================
# OOD-specific chronological day split
# =============================================================================


def complete_calendar_days(
    times: pd.DatetimeIndex,
    indices: Array,
    expected_per_day: int,
    sampling_hours: int,
) -> List[pd.Timestamp]:
    frame = pd.DataFrame(
        {
            "time": pd.DatetimeIndex(times)[indices],
            "idx": np.asarray(indices, dtype=int),
        }
    )
    frame["date"] = frame["time"].dt.normalize()
    days: List[pd.Timestamp] = []
    for date, group in frame.groupby("date", sort=True):
        group = group.sort_values("time")
        if len(group) != expected_per_day:
            continue
        gaps = (
            group["time"].diff().dropna().dt.total_seconds().to_numpy()
            / 3600.0
        )
        if len(gaps) and not np.allclose(gaps, float(sampling_hours)):
            continue
        days.append(pd.Timestamp(date))
    return days


def ood_specific_partition_by_day(
    times: pd.DatetimeIndex,
    train_end: int,
    expected_per_day: int,
    sampling_hours: int,
    posttrain_cal_fraction: float,
    posttrain_validation_fraction: float,
) -> Tuple[Array, Dict[str, List[str]]]:
    """
    Preserve the exact Experiment-B training prefix. Split only complete
    post-training days chronologically into calibration/validation/test.
    """
    n = len(times)
    partition = np.full(n, "unused", dtype=object)
    partition[:train_end] = "train"

    post_idx = np.arange(train_end, n, dtype=int)
    days = complete_calendar_days(
        times=times,
        indices=post_idx,
        expected_per_day=expected_per_day,
        sampling_hours=sampling_hours,
    )
    if len(days) < 12:
        raise RuntimeError("Too few complete post-training days for D v3 split.")

    n_days = len(days)
    n_cal = int(round(posttrain_cal_fraction * n_days))
    n_val = int(round(posttrain_validation_fraction * n_days))
    n_cal = max(n_cal, 1)
    n_val = max(n_val, 1)
    if n_cal + n_val >= n_days:
        raise ValueError(
            "Post-training calibration + validation fractions leave no test days."
        )

    cal_days = days[:n_cal]
    val_days = days[n_cal : n_cal + n_val]
    test_days = days[n_cal + n_val :]

    date_values = pd.DatetimeIndex(times).normalize()
    for d in cal_days:
        partition[date_values == d] = "calibration"
    for d in val_days:
        partition[date_values == d] = "validation"
    for d in test_days:
        partition[date_values == d] = "test"

    meta = {
        "calibration_days": [str(d.date()) for d in cal_days],
        "validation_days": [str(d.date()) for d in val_days],
        "test_days": [str(d.date()) for d in test_days],
    }
    return partition, meta


# =============================================================================
# Daily batch statistics and conformal calibration
# =============================================================================


BATCH_STATISTIC_ORDER = [
    "trimmed_mean_dropmax",
    "median",
    "top2_mean",
    "mean",
    "q75",
    "max",
]


def batch_statistics(values: Array) -> Dict[str, float]:
    x = np.asarray(values, dtype=float)
    if len(x) < 2:
        raise ValueError("A daily batch needs at least two field scores.")

    x_sorted = np.sort(x)
    top2 = x_sorted[-2:]

    # Robust persistent-daily summaries added in D v3 R4.
    # median: central structural state of the day.
    # trimmed_mean_dropmax: mean after discarding the single largest 3-hour
    # field score, preventing one isolated spike from dominating the day.
    trimmed_dropmax = x_sorted[:-1]

    return {
        "batch_max": float(np.max(x)),
        "batch_mean": float(np.mean(x)),
        "batch_median": float(np.median(x)),
        "batch_trimmed_mean_dropmax": float(np.mean(trimmed_dropmax)),
        "batch_q75": float(np.quantile(x, 0.75)),
        "batch_top2_mean": float(np.mean(top2)),
    }


def statistic_column(name: str) -> str:
    mapping = {
        "max": "batch_max",
        "mean": "batch_mean",
        "median": "batch_median",
        "trimmed_mean_dropmax": "batch_trimmed_mean_dropmax",
        "q75": "batch_q75",
        "top2_mean": "batch_top2_mean",
    }
    if name not in mapping:
        raise KeyError(f"Unknown batch statistic: {name}")
    return mapping[name]


def make_daily_batches(
    times: pd.DatetimeIndex,
    partition: Array,
    scores: Array,
    novelty_ood: Array,
    novelty_distance2: Array,
    expected_per_day: int,
    sampling_hours: int,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "time": pd.DatetimeIndex(times),
            "partition": np.asarray(partition, dtype=object),
            "score": np.asarray(scores, dtype=float),
            "field_ood": np.asarray(novelty_ood, dtype=bool),
            "novelty_distance2": np.asarray(novelty_distance2, dtype=float),
        }
    )
    frame = frame[frame["partition"] != "unused"].copy()
    frame["date"] = frame["time"].dt.normalize()

    rows = []
    for (part, date), group in frame.groupby(["partition", "date"], sort=True):
        group = group.sort_values("time")
        if len(group) != expected_per_day:
            continue
        gaps = (
            group["time"].diff().dropna().dt.total_seconds().to_numpy()
            / 3600.0
        )
        if len(gaps) and not np.allclose(gaps, float(sampling_hours)):
            continue

        n_ood = int(group["field_ood"].sum())
        row = {
            "partition": str(part),
            "date": str(pd.Timestamp(date).date()),
            "n_fields": int(len(group)),
            "max_novelty_distance2": float(group["novelty_distance2"].max()),
            "n_novelty_ood_fields": n_ood,
            "ood_fraction": float(n_ood / len(group)),
        }
        row.update(batch_statistics(group["score"].to_numpy(dtype=float)))
        rows.append(row)
    return pd.DataFrame(rows)


def conformal_quantile(calibration_scores: Array, alpha: float) -> float:
    scores = np.sort(np.asarray(calibration_scores, dtype=float))
    n = len(scores)
    if n == 0:
        raise ValueError("No calibration scores.")
    # alpha=0 is a deliberate no-alarm feasibility baseline. No finite
    # conformal p-value can satisfy p <= 0, so the equivalent score threshold
    # is +infinity. We keep that convention internally.
    if alpha <= 0.0:
        return float("inf")
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)
    return float(scores[k - 1])


def attainable_conformal_alpha_grid(n_calibration: int) -> List[float]:
    """Return all distinct attainable split-conformal alarm levels.

    With N calibration batches, p-values lie on k/(N+1). Searching any
    alpha between adjacent grid points produces exactly the same alarm set,
    so there is no statistical benefit to a finer continuous threshold sweep.
    Alpha=0 is included only to guarantee feasibility of the FPR-constrained
    validation optimization.
    """
    if n_calibration <= 0:
        raise ValueError("n_calibration must be positive.")
    denom = float(n_calibration + 1)
    return [k / denom for k in range(1, n_calibration + 1)]


def conformal_p_values(
    calibration_scores: Array,
    evaluation_scores: Array,
) -> Array:
    cal = np.asarray(calibration_scores, dtype=float)
    test = np.asarray(evaluation_scores, dtype=float)
    return np.asarray(
        [
            (1.0 + float(np.sum(cal >= value))) / (len(cal) + 1.0)
            for value in test
        ],
        dtype=float,
    )


# =============================================================================
# Evaluation metrics (no sklearn dependency)
# =============================================================================


def safe_divide(a: float, b: float) -> float:
    return float(a / b) if b > 0 else float("nan")


def roc_auc_binary(y_true: Array, score: Array) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(s).rank(method="average").to_numpy(dtype=float)
    rank_sum_pos = float(np.sum(ranks[y == 1]))
    return float(
        (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    )


def average_precision_binary(y_true: Array, score: Array) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    precision = tp / np.maximum(tp + fp, 1)
    return float(np.sum(precision[y_sorted == 1]) / n_pos)


def classification_metrics(
    y_true: Array,
    score: Array,
    alarm: Array,
) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    a = np.asarray(alarm, dtype=bool)

    tp = int(np.sum((y == 1) & a))
    fp = int(np.sum((y == 0) & a))
    fn = int(np.sum((y == 1) & (~a)))
    tn = int(np.sum((y == 0) & (~a)))

    sensitivity = safe_divide(tp, tp + fn)
    specificity = safe_divide(tn, tn + fp)
    precision = safe_divide(tp, tp + fp)

    if (
        np.isfinite(precision)
        and np.isfinite(sensitivity)
        and precision + sensitivity > 0
    ):
        f1 = 2.0 * precision * sensitivity / (precision + sensitivity)
    else:
        f1 = float("nan")

    if np.isfinite(sensitivity) and np.isfinite(specificity):
        balanced = 0.5 * (sensitivity + specificity)
    else:
        balanced = float("nan")

    return {
        "n_batches": int(len(y)),
        "n_ood_batches": int(np.sum(y == 1)),
        "n_id_batches": int(np.sum(y == 0)),
        "auroc": roc_auc_binary(y, s),
        "auprc_average_precision": average_precision_binary(y, s),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "sensitivity_recall": sensitivity,
        "specificity": specificity,
        "false_positive_rate_id": safe_divide(fp, fp + tn),
        "precision": precision,
        "f1": float(f1),
        "balanced_accuracy": float(balanced),
    }


# =============================================================================
# Validation-only BUDGETED score-threshold selection
# =============================================================================


def calibration_tail_level(
    calibration_scores: Array,
    threshold: float,
) -> float:
    cal = np.asarray(calibration_scores, dtype=float)
    cal = cal[np.isfinite(cal)]
    if len(cal) == 0:
        raise ValueError("No finite calibration scores.")
    return float(
        (1.0 + np.sum(cal >= float(threshold)))
        / (len(cal) + 1.0)
    )


def evaluate_score_threshold_candidate(
    calibration_batches: pd.DataFrame,
    evaluation_batches: pd.DataFrame,
    statistic: str,
    threshold: float,
    ood_batch_fraction: float,
) -> Tuple[Dict[str, float], Array]:
    col = statistic_column(statistic)
    cal_scores = calibration_batches[col].to_numpy(dtype=float)
    eval_scores = evaluation_batches[col].to_numpy(dtype=float)

    pvalues = conformal_p_values(cal_scores, eval_scores)
    alarm = eval_scores >= float(threshold)

    y = (
        evaluation_batches["ood_fraction"].to_numpy(dtype=float)
        >= ood_batch_fraction
    ).astype(int)

    metrics = classification_metrics(y, eval_scores, alarm)
    metrics.update(
        {
            "batch_statistic": statistic,
            "score_threshold": float(threshold),
            "calibration_tail_alpha": calibration_tail_level(
                cal_scores, float(threshold)
            ),
            "minimum_attainable_conformal_p": float(
                1.0 / (len(cal_scores) + 1.0)
            ),
            "median_p_value_id": (
                float(np.median(pvalues[y == 0]))
                if np.any(y == 0)
                else float("nan")
            ),
            "median_p_value_ood": (
                float(np.median(pvalues[y == 1]))
                if np.any(y == 1)
                else float("nan")
            ),
        }
    )
    return metrics, pvalues


def budgeted_validation_threshold(
    id_scores: Array,
    fpr_limit: float,
) -> Tuple[float, int, int, int, float]:
    x = np.asarray(id_scores, dtype=float)
    x = x[np.isfinite(x)]

    if len(x) == 0:
        raise ValueError("No finite validation-ID scores available.")
    if not (0.0 <= float(fpr_limit) < 1.0):
        raise ValueError("fpr_limit must lie in [0,1).")

    n_id = int(len(x))
    max_fp_allowed = int(
        np.floor(float(fpr_limit) * n_id + 1e-12)
    )
    max_fp_allowed = min(
        max(max_fp_allowed, 0),
        n_id - 1,
    )

    desc = np.sort(x)[::-1]
    boundary = float(desc[max_fp_allowed])
    threshold = float(np.nextafter(boundary, np.inf))

    realized_fp = int(np.sum(x >= threshold))
    realized_fpr = float(realized_fp / n_id)

    if realized_fpr > float(fpr_limit) + 1e-12:
        raise RuntimeError(
            f"Budgeted threshold construction failed: "
            f"FPR={realized_fpr:.6f} > {fpr_limit:.6f}."
        )

    return threshold, max_fp_allowed, n_id, realized_fp, realized_fpr


def select_budgeted_statistic(
    table: pd.DataFrame,
    fpr_limit: float,
) -> pd.Series:
    work = table.copy()
    fixed_rank = {name: i for i, name in enumerate(BATCH_STATISTIC_ORDER)}
    work["statistic_tiebreak_rank"] = work["batch_statistic"].map(fixed_rank)

    feasible = work[
        np.isfinite(work["false_positive_rate_id"])
        & (
            work["false_positive_rate_id"]
            <= float(fpr_limit) + 1e-12
        )
    ].copy()

    if len(feasible) == 0:
        raise RuntimeError(
            "No budgeted statistic satisfies the validation FPR cap."
        )

    powered = feasible[
        feasible["sensitivity_recall"] > 0
    ].copy()
    if len(powered) > 0:
        feasible = powered

    ranked = feasible.sort_values(
        by=[
            "sensitivity_recall",
            "auprc_average_precision",
            "auroc",
            "precision",
            "false_positive_rate_id",
            "statistic_tiebreak_rank",
        ],
        ascending=[False, False, False, False, True, True],
        kind="mergesort",
    )
    return ranked.iloc[0]


def ranking_performance_table(
    validation_batches: pd.DataFrame,
    test_batches: pd.DataFrame,
    statistic_grid: Sequence[str],
    ood_batch_fraction: float,
) -> pd.DataFrame:
    """Threshold-free AUROC/AUPRC for every prespecified batch statistic.

    The all-statistics test table is diagnostic only.  The main-paper ranking
    result must use the statistic selected on validation, not whichever test
    statistic happens to rank best.
    """
    rows = []
    for statistic in statistic_grid:
        col = statistic_column(statistic)
        for split_name, frame in (
            ("validation", validation_batches),
            ("final_test", test_batches),
        ):
            y = (
                frame["ood_fraction"].to_numpy(dtype=float)
                >= ood_batch_fraction
            ).astype(int)
            scores = frame[col].to_numpy(dtype=float)
            rows.append(
                {
                    "split": split_name,
                    "batch_statistic": statistic,
                    "n_batches": int(len(frame)),
                    "n_ood_batches": int(np.sum(y == 1)),
                    "n_id_batches": int(np.sum(y == 0)),
                    "auroc": roc_auc_binary(y, scores),
                    "auprc_average_precision": average_precision_binary(y, scores),
                    "ood_prevalence": float(np.mean(y == 1)),
                }
            )
    return pd.DataFrame(rows)


def sensitivity_curve_table(
    calibration_batches: pd.DataFrame,
    validation_batches: pd.DataFrame,
    test_batches: pd.DataFrame,
    statistic_grid: Sequence[str],
    fpr_budgets: Sequence[float],
    ood_batch_fraction: float,
) -> pd.DataFrame:
    """Validation-selected operating points over prespecified FPR budgets.

    For each gamma, every statistic receives its least-conservative validation
    threshold satisfying FPR_val <= gamma.  The statistic is selected using
    validation only.  The resulting (statistic, threshold) pair is then applied
    unchanged to final test.

    IMPORTANT: this curve is a sensitivity analysis.  It must not be used to
    choose gamma after looking at final-test performance.
    """
    y_val = validation_batches["ood_label"].to_numpy(dtype=int)
    y_test = test_batches["ood_label"].to_numpy(dtype=int)
    rows = []

    for gamma in fpr_budgets:
        candidate_rows = []
        for statistic in statistic_grid:
            col = statistic_column(statistic)
            val_scores = validation_batches[col].to_numpy(dtype=float)
            val_id_scores = val_scores[y_val == 0]

            (
                threshold,
                allowed_fp,
                n_id,
                realized_fp,
                realized_fpr,
            ) = budgeted_validation_threshold(
                id_scores=val_id_scores,
                fpr_limit=float(gamma),
            )

            val_alarm = val_scores >= threshold
            val_metrics = classification_metrics(
                y_val, val_scores, val_alarm
            )
            val_metrics.update(
                {
                    "batch_statistic": statistic,
                    "score_threshold": float(threshold),
                    "max_fp_allowed": int(allowed_fp),
                    "n_validation_id": int(n_id),
                    "realized_budget_fp": int(realized_fp),
                    "realized_budget_fpr": float(realized_fpr),
                }
            )
            candidate_rows.append(val_metrics)

        candidates = pd.DataFrame(candidate_rows)
        chosen = select_budgeted_statistic(
            candidates, fpr_limit=float(gamma)
        )

        statistic = str(chosen["batch_statistic"])
        threshold = float(chosen["score_threshold"])
        col = statistic_column(statistic)
        test_scores = test_batches[col].to_numpy(dtype=float)
        test_alarm = test_scores >= threshold
        test_metrics = classification_metrics(
            y_test, test_scores, test_alarm
        )

        rows.append(
            {
                "validation_fpr_budget": float(gamma),
                "selected_batch_statistic": statistic,
                "selected_score_threshold": threshold,
                "validation_tpr": float(chosen["sensitivity_recall"]),
                "validation_fpr": float(chosen["false_positive_rate_id"]),
                "validation_tp": int(chosen["tp"]),
                "validation_fp": int(chosen["fp"]),
                "validation_auroc": float(chosen["auroc"]),
                "validation_auprc": float(chosen["auprc_average_precision"]),
                "final_test_tpr": float(test_metrics["sensitivity_recall"]),
                "final_test_fpr": float(test_metrics["false_positive_rate_id"]),
                "final_test_tp": int(test_metrics["tp"]),
                "final_test_fp": int(test_metrics["fp"]),
                "final_test_auroc": float(test_metrics["auroc"]),
                "final_test_auprc": float(test_metrics["auprc_average_precision"]),
                "n_validation_id": int(chosen["n_id_batches"]),
                "n_validation_ood": int(chosen["n_ood_batches"]),
                "n_final_test_id": int(test_metrics["n_id_batches"]),
                "n_final_test_ood": int(test_metrics["n_ood_batches"]),
            }
        )

    return pd.DataFrame(rows)


# =============================================================================
# Argument parsing helpers
# =============================================================================


def parse_float_grid(text: str) -> List[float]:
    out = []
    for token in text.split(","):
        token = token.strip()
        if token:
            out.append(float(token))
    if not out:
        raise ValueError("Empty float grid.")
    return out


def parse_statistic_grid(text: str) -> List[str]:
    out = [x.strip() for x in text.split(",") if x.strip()]
    allowed = set(BATCH_STATISTIC_ORDER)
    unknown = [x for x in out if x not in allowed]
    if unknown:
        raise ValueError(
            f"Unknown batch statistics {unknown}; allowed={sorted(allowed)}"
        )
    if not out:
        raise ValueError("Empty batch-statistic grid.")
    return out


# =============================================================================
# Main experiment
# =============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Experiment D v3: validation-selected block-conformal OOD "
            "diagnostic for Meteostat Experiment B"
        )
    )
    parser.add_argument(
        "--experiment-b-results",
        default="results/experiment_B/meteostat_context_geometry_paper",
    )
    parser.add_argument(
        "--output-dir",
        default="results/experiment_D/meteostat_ood_conformal_v3",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Optional override only if the Experiment-B CSV path moved.",
    )
    parser.add_argument("--novelty-quantile", type=float, default=0.95)
    parser.add_argument("--ood-batch-fraction", type=float, default=0.25)
    parser.add_argument("--batch-hours", type=int, default=24)
    parser.add_argument("--minimum-group-reference", type=int, default=40)

    # OOD-specific post-training split: 3/8 cal, 2/8 validation, 3/8 test.
    parser.add_argument("--posttrain-cal-fraction", type=float, default=0.375)
    parser.add_argument("--posttrain-validation-fraction", type=float, default=0.25)

    # Prespecified validation candidates.
    parser.add_argument(
        "--batch-statistics",
        default="max,mean,median,trimmed_mean_dropmax,q75,top2_mean",
        help=(
            "Comma-separated subset of max,mean,median,"
            "trimmed_mean_dropmax,q75,top2_mean."
        ),
    )
    parser.add_argument(
        "--selection-fpr-limit",
        type=float,
        default=0.05,
        help="Validation ID FPR constraint for candidate selection.",
    )
    parser.add_argument(
        "--sensitivity-fpr-grid",
        default="0.00,0.05,0.10,0.15,0.20",
        help=(
            "Prespecified validation-ID FPR budgets for the sensitivity curve. "
            "These are reported descriptively and are NOT used to replace the "
            "primary --selection-fpr-limit operating point."
        ),
    )
    args = parser.parse_args()

    if not (0.5 < args.novelty_quantile < 1.0):
        raise ValueError("--novelty-quantile must lie in (0.5,1).")
    if not (0.0 < args.ood_batch_fraction <= 1.0):
        raise ValueError("--ood-batch-fraction must lie in (0,1].")
    if not (0.0 < args.selection_fpr_limit < 1.0):
        raise ValueError("--selection-fpr-limit must lie in (0,1).")
    if not (0.0 < args.posttrain_cal_fraction < 1.0):
        raise ValueError("--posttrain-cal-fraction must lie in (0,1).")
    if not (0.0 < args.posttrain_validation_fraction < 1.0):
        raise ValueError("--posttrain-validation-fraction must lie in (0,1).")
    if args.posttrain_cal_fraction + args.posttrain_validation_fraction >= 1.0:
        raise ValueError("Post-training cal + validation fractions must sum to < 1.")

    statistic_grid = parse_statistic_grid(args.batch_statistics)
    sensitivity_fpr_grid = parse_float_grid(args.sensitivity_fpr_grid)
    if any((g < 0.0 or g >= 1.0) for g in sensitivity_fpr_grid):
        raise ValueError("--sensitivity-fpr-grid values must lie in [0,1).")
    # Preserve order but remove exact duplicates.
    sensitivity_fpr_grid = list(dict.fromkeys(float(g) for g in sensitivity_fpr_grid))

    try:
        start = Path(__file__).resolve().parent
    except NameError:
        start = Path.cwd()
    repo_root = find_repo_root(start)
    B = import_experiment_b(repo_root)

    b_results = Path(args.experiment_b_results)
    if not b_results.is_absolute():
        b_results = repo_root / b_results
    if not b_results.exists():
        raise FileNotFoundError(f"Experiment-B results not found: {b_results}")

    out = Path(args.output_dir)
    if not out.is_absolute():
        out = repo_root / out
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_experiment_b_config(B, b_results)
    csv_path = resolve_csv_path(repo_root, cfg.csv_path, args.csv)
    dataset = B.load_and_prepare_meteostat(csv_path, cfg)

    # -------------------------------------------------------------------------
    # Exact Experiment-B preprocessing; ONLY the downstream OOD split changes.
    # -------------------------------------------------------------------------
    transform = B.MeteostatSupportTransform()
    y_transformed = transform.forward(dataset.y_physical)
    train_end, _original_cal_end = B.chronological_split_indices(
        len(y_transformed), cfg
    )
    standardizer = B.FieldStandardizer.fit(y_transformed[:train_end])
    y_raw = standardizer.transform(y_transformed)
    climatology = B.DiurnalClimatology.fit(
        y_raw[:train_end], dataset.times[:train_end]
    )
    y_anomaly = climatology.transform(y_raw, dataset.times)

    anomaly_features, _ = B.build_anomaly_regime_features(
        y_anomaly,
        dataset.times,
        cfg.sampling_hours,
        cfg.regime_tendency_hours,
        cfg.regime_smoothing_hours,
    )

    (
        regimes,
        novelty_distance2,
        novelty_thresholds,
        _,
        field_ood,
    ) = regime_novelty(
        B=B,
        features=anomaly_features,
        train_end=train_end,
        n_regimes=cfg.n_regimes,
        seed=cfg.seed + 11,  # exact Experiment-B anomaly-regime seed
        novelty_quantile=args.novelty_quantile,
    )

    seasons = np.asarray(B.season_labels(dataset.times), dtype=object)

    if args.batch_hours != 24:
        raise ValueError("D v3 currently uses complete calendar-day batches.")
    if args.batch_hours % cfg.sampling_hours != 0:
        raise ValueError("--batch-hours must be divisible by sampling_hours.")
    fields_per_batch = args.batch_hours // cfg.sampling_hours

    partition, split_meta = ood_specific_partition_by_day(
        times=dataset.times,
        train_end=train_end,
        expected_per_day=fields_per_batch,
        sampling_hours=cfg.sampling_hours,
        posttrain_cal_fraction=args.posttrain_cal_fraction,
        posttrain_validation_fraction=args.posttrain_validation_fraction,
    )

    # -------------------------------------------------------------------------
    # Structural score from already-fitted Experiment-B anomaly geometry.
    # -------------------------------------------------------------------------
    mean_weight, mean_weight_path = load_anomaly_mean_weight(b_results)
    energy = graph_energy(y_anomaly, dataset.edges, mean_weight)
    score, reference_source, reference_table = normalized_graph_energy_score(
        energy=energy,
        seasons=seasons,
        regimes=regimes,
        train_end=train_end,
        minimum_reference=args.minimum_group_reference,
    )

    field_table = pd.DataFrame(
        {
            "time": dataset.times,
            "ood_partition_v3": partition,
            "season": seasons,
            "anomaly_regime_index": regimes,
            "context_novelty_distance2": novelty_distance2,
            "context_novelty_threshold": [
                novelty_thresholds[int(r)] for r in regimes
            ],
            "context_novelty_ood": field_ood,
            "graph_energy_anomaly_geometry": energy,
            "graph_energy_robust_z": score,
            "graph_energy_reference_source": reference_source,
        }
    )
    field_table.to_csv(out / "ood_field_scores_v3.csv", index=False)
    reference_table.to_csv(
        out / "graph_energy_training_references_v3.csv", index=False
    )

    pd.DataFrame(
        [
            {
                "anomaly_regime_index": int(regime),
                "training_novelty_quantile": float(args.novelty_quantile),
                "distance2_threshold": float(threshold),
                "n_training_fields": int(np.sum(regimes[:train_end] == regime)),
            }
            for regime, threshold in sorted(novelty_thresholds.items())
        ]
    ).to_csv(out / "ood_novelty_thresholds_v3.csv", index=False)

    batches = make_daily_batches(
        times=dataset.times,
        partition=partition,
        scores=score,
        novelty_ood=field_ood,
        novelty_distance2=novelty_distance2,
        expected_per_day=fields_per_batch,
        sampling_hours=cfg.sampling_hours,
    )
    batches["ood_label"] = (
        batches["ood_fraction"] >= args.ood_batch_fraction
    ).astype(int)

    # Calibration is clean-ID ONLY; validation/test labels are never used here.
    cal_batches = batches[
        (batches["partition"] == "calibration")
        & (batches["n_novelty_ood_fields"] == 0)
    ].copy()
    val_batches = batches[batches["partition"] == "validation"].copy()
    test_batches = batches[batches["partition"] == "test"].copy()

    if len(cal_batches) == 0:
        raise RuntimeError("No clean-ID calibration batches remain.")
    if not (np.any(val_batches["ood_label"] == 1) and np.any(val_batches["ood_label"] == 0)):
        raise RuntimeError(
            "Validation period does not contain both ID and OOD days; cannot "
            "apply the prespecified TPR/FPR selection rule."
        )
    if not (np.any(test_batches["ood_label"] == 1) and np.any(test_batches["ood_label"] == 0)):
        raise RuntimeError(
            "Final test period does not contain both ID and OOD days; AUROC/AUPRC undefined."
        )

    # -------------------------------------------------------------------------
    # >>> BUDGETED FIX
    # One least-conservative feasible threshold per batch statistic.
    # -------------------------------------------------------------------------
    y_val = val_batches["ood_label"].to_numpy(dtype=int)
    n_validation_id = int(np.sum(y_val == 0))
    n_validation_ood = int(np.sum(y_val == 1))
    max_fp_budget = int(
        np.floor(float(args.selection_fpr_limit) * n_validation_id + 1e-12)
    )

    print(f"[Experiment D v3 build] {BUILD_ID}")
    print("\nValidation operating-point budget")
    print("---------------------------------")
    print(f"validation ID days = {n_validation_id}")
    print(f"validation OOD days = {n_validation_ood}")
    print(f"FPR limit = {args.selection_fpr_limit:.3f}")
    print(
        "maximum allowed validation-ID false positives = "
        f"{max_fp_budget}"
    )

    selection_rows = []
    validation_pvalues_by_statistic: Dict[str, Array] = {}

    for statistic in statistic_grid:
        col = statistic_column(statistic)
        val_scores = val_batches[col].to_numpy(dtype=float)
        cal_scores = cal_batches[col].to_numpy(dtype=float)

        validation_pvalues_by_statistic[statistic] = conformal_p_values(
            cal_scores, val_scores
        )

        validation_id_scores = val_scores[y_val == 0]

        (
            threshold,
            allowed_fp,
            n_id,
            realized_fp,
            realized_fpr,
        ) = budgeted_validation_threshold(
            id_scores=validation_id_scores,
            fpr_limit=args.selection_fpr_limit,
        )

        metrics, _ = evaluate_score_threshold_candidate(
            calibration_batches=cal_batches,
            evaluation_batches=val_batches,
            statistic=statistic,
            threshold=threshold,
            ood_batch_fraction=args.ood_batch_fraction,
        )

        metrics.update(
            {
                "selection_fpr_limit": float(args.selection_fpr_limit),
                "n_validation_id": int(n_id),
                "max_fp_allowed": int(allowed_fp),
                "realized_validation_fp_from_budget_rule": int(realized_fp),
                "realized_validation_fpr_from_budget_rule": float(realized_fpr),
                "meets_fpr_constraint": bool(
                    metrics["false_positive_rate_id"]
                    <= args.selection_fpr_limit + 1e-12
                ),
            }
        )
        selection_rows.append(metrics)

    selection_table = pd.DataFrame(selection_rows)
    chosen = select_budgeted_statistic(
        selection_table,
        fpr_limit=args.selection_fpr_limit,
    )

    selected_statistic = str(chosen["batch_statistic"])
    selected_threshold = float(chosen["score_threshold"])
    selected_calibration_tail_alpha = float(
        chosen["calibration_tail_alpha"]
    )
    selected_col = statistic_column(selected_statistic)

    selection_table["selected"] = (
        selection_table["batch_statistic"] == selected_statistic
    )
    selection_table.to_csv(
        out / "ood_validation_model_selection.csv",
        index=False,
    )

    selected_val_scores = val_batches[selected_col].to_numpy(dtype=float)
    selected_val_p = validation_pvalues_by_statistic[selected_statistic]

    val_batches["selected_batch_statistic"] = selected_statistic
    val_batches["selected_batch_score"] = selected_val_scores
    val_batches["selected_score_threshold"] = selected_threshold
    val_batches["calibration_tail_alpha_at_threshold"] = (
        selected_calibration_tail_alpha
    )
    val_batches["conformal_p_value"] = selected_val_p
    val_batches["alarm"] = selected_val_scores >= selected_threshold
    val_batches.to_csv(
        out / "ood_validation_batches_v3.csv",
        index=False,
    )

    test_scores = test_batches[selected_col].to_numpy(dtype=float)
    cal_scores = cal_batches[selected_col].to_numpy(dtype=float)
    test_pvalues = conformal_p_values(cal_scores, test_scores)
    test_alarm = test_scores >= selected_threshold
    y_test = test_batches["ood_label"].to_numpy(dtype=int)

    selected_test_metrics = classification_metrics(
        y_test, test_scores, test_alarm
    )
    selected_test_metrics.update(
        {
            "selected_batch_statistic": selected_statistic,
            "selected_score_threshold": selected_threshold,
            "calibration_tail_alpha_at_threshold": (
                selected_calibration_tail_alpha
            ),
            "selection_fpr_limit": float(args.selection_fpr_limit),
            "validation_constraint_met": bool(
                float(chosen["false_positive_rate_id"])
                <= args.selection_fpr_limit + 1e-12
            ),
            "novelty_quantile": float(args.novelty_quantile),
            "ood_batch_fraction": float(args.ood_batch_fraction),
            "batch_hours": int(args.batch_hours),
            "fields_per_batch": int(fields_per_batch),
            "n_clean_id_calibration_batches": int(len(cal_batches)),
            "n_validation_batches": int(len(val_batches)),
            "n_final_test_batches": int(len(test_batches)),
            "minimum_attainable_conformal_p": float(
                1.0 / (len(cal_batches) + 1.0)
            ),
        }
    )

    test_batches["selected_batch_statistic"] = selected_statistic
    test_batches["selected_batch_score"] = test_scores
    test_batches["selected_score_threshold"] = selected_threshold
    test_batches["calibration_tail_alpha_at_threshold"] = (
        selected_calibration_tail_alpha
    )
    test_batches["conformal_p_value"] = test_pvalues
    test_batches["conformal_anomaly_score"] = -np.log10(
        np.maximum(test_pvalues, 1e-300)
    )
    test_batches["alarm"] = test_alarm

    cal_batches["used_for_conformal_calibration"] = True
    cal_batches["selected_batch_statistic"] = selected_statistic
    cal_batches["selected_score_threshold"] = selected_threshold
    cal_batches["calibration_tail_alpha_at_threshold"] = (
        selected_calibration_tail_alpha
    )

    cal_batches.to_csv(out / "ood_calibration_batches_v3.csv", index=False)
    test_batches.to_csv(out / "ood_test_batches_v3.csv", index=False)
    pd.DataFrame([selected_test_metrics]).to_csv(
        out / "ood_final_test_metrics_selected.csv", index=False
    )

    # -------------------------------------------------------------------------
    # Threshold-free ranking summary and prespecified operating sensitivity.
    # -------------------------------------------------------------------------
    ranking_table = ranking_performance_table(
        validation_batches=val_batches,
        test_batches=test_batches,
        statistic_grid=statistic_grid,
        ood_batch_fraction=args.ood_batch_fraction,
    )
    ranking_table["selected_primary_statistic"] = (
        ranking_table["batch_statistic"] == selected_statistic
    )
    ranking_table.to_csv(
        out / "ood_ranking_performance.csv",
        index=False,
    )

    sensitivity_table = sensitivity_curve_table(
        calibration_batches=cal_batches,
        validation_batches=val_batches,
        test_batches=test_batches,
        statistic_grid=statistic_grid,
        fpr_budgets=sensitivity_fpr_grid,
        ood_batch_fraction=args.ood_batch_fraction,
    )
    sensitivity_table["is_primary_fpr_budget"] = np.isclose(
        sensitivity_table["validation_fpr_budget"].to_numpy(dtype=float),
        float(args.selection_fpr_limit),
    )
    sensitivity_table.to_csv(
        out / "ood_sensitivity_curve.csv",
        index=False,
    )

    selected_main_paper_metrics = {
        "selected_batch_statistic": selected_statistic,
        "selected_score_threshold": selected_threshold,
        "validation_fpr_budget": float(args.selection_fpr_limit),
        "validation_auroc": float(chosen["auroc"]),
        "validation_auprc": float(chosen["auprc_average_precision"]),
        "validation_tpr": float(chosen["sensitivity_recall"]),
        "validation_fpr": float(chosen["false_positive_rate_id"]),
        "validation_tp": int(chosen["tp"]),
        "validation_fp": int(chosen["fp"]),
        "final_test_auroc": float(selected_test_metrics["auroc"]),
        "final_test_auprc": float(selected_test_metrics["auprc_average_precision"]),
        "final_test_tpr": float(selected_test_metrics["sensitivity_recall"]),
        "final_test_fpr": float(selected_test_metrics["false_positive_rate_id"]),
        "final_test_tp": int(selected_test_metrics["tp"]),
        "final_test_fp": int(selected_test_metrics["fp"]),
        "final_test_n_ood": int(selected_test_metrics["n_ood_batches"]),
        "final_test_n_id": int(selected_test_metrics["n_id_batches"]),
    }
    pd.DataFrame([selected_main_paper_metrics]).to_csv(
        out / "ood_main_paper_metrics.csv",
        index=False,
    )

    allowed_fp = int(chosen["max_fp_allowed"])
    actual_validation_fp = int(chosen["fp"])

    selection_record = {
        "build_id": BUILD_ID,
        "selected_batch_statistic": selected_statistic,
        "selected_score_threshold": selected_threshold,
        "calibration_tail_alpha_at_threshold": selected_calibration_tail_alpha,
        "selection_fpr_limit": float(args.selection_fpr_limit),
        "n_validation_id_batches": int(chosen["n_id_batches"]),
        "max_validation_false_positives_allowed": allowed_fp,
        "actual_validation_false_positives": actual_validation_fp,
        "selection_rule": (
            "For each batch statistic, set the threshold immediately above "
            "the (K+1)-st largest validation-ID score, where "
            "K=floor(gamma*n_ID). This is the least-conservative threshold "
            "satisfying validation FPR <= gamma. Then select the statistic "
            "with highest validation TPR."
        ),
        "constraint_met": bool(
            float(chosen["false_positive_rate_id"])
            <= args.selection_fpr_limit + 1e-12
        ),
        "selected_validation_metrics": {
            key: json_safe(chosen[key])
            for key in selection_table.columns
            if key in chosen.index and key != "selected"
        },
        "selected_final_test_metrics": selected_test_metrics,
    }
    write_json(
        out / "ood_selected_model_and_test_summary.json",
        selection_record,
    )

    summary = {
        "experiment": "D_v3_meteostat_budgeted_robust_statistics_structural_ood",
        "build_id": BUILD_ID,
        "experiment_b_results": str(b_results),
        "global_anomaly_mean_weight_file": str(mean_weight_path),
        "csv": str(csv_path),
        "selection": selection_record,
        "sensitivity_fpr_grid": sensitivity_fpr_grid,
    }
    write_json(out / "ood_summary_v3.json", summary)

    print("\nExperiment D v3 complete")
    print("------------------------")
    print(f"build = {BUILD_ID}")
    print(
        f"training fields = {train_end}; post-training days: "
        f"cal={int(np.sum(batches['partition']=='calibration'))}, "
        f"val={len(val_batches)}, test={len(test_batches)}"
    )
    print(
        f"clean-ID calibration days = {len(cal_batches)}, "
        f"minimum conformal p={1/(len(cal_batches)+1):.4f}"
    )
    print(
        "selected on validation: "
        f"statistic={selected_statistic}, "
        f"score_threshold={selected_threshold:.6g}, "
        f"calibration_tail_alpha={selected_calibration_tail_alpha:.4f}, "
        f"TPR={float(chosen['sensitivity_recall']):.3f}, "
        f"FPR={float(chosen['false_positive_rate_id']):.3f}, "
        f"FP={actual_validation_fp}/{int(chosen['n_id_batches'])}, "
        f"allowed_FP={allowed_fp}, "
        "constraint_met=True"
    )
    print(
        "FINAL TEST (locked candidate): "
        f"ID={selected_test_metrics['n_id_batches']}, "
        f"OOD={selected_test_metrics['n_ood_batches']}, "
        f"AUROC={selected_test_metrics['auroc']:.3f}, "
        f"AUPRC={selected_test_metrics['auprc_average_precision']:.3f}, "
        f"TPR={selected_test_metrics['sensitivity_recall']:.3f}, "
        f"FPR={selected_test_metrics['false_positive_rate_id']:.3f}"
    )
    print(f"outputs: {out.resolve()}")


if __name__ == "__main__":
    main()
