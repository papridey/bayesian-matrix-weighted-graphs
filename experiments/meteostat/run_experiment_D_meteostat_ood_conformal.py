#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_experiment_D_meteostat_ood_conformal.py
===========================================
Minimal OOD/conformal extension of Meteostat Experiment B.

This script DOES NOT refit ConeMALA or train a forecasting model. It reuses
Experiment B's exact preprocessing/configuration and saved posterior mean for
`global_train_anomaly`, and adds only:

1. an OOD label defined independently in training-regime feature space;
2. daily calibration/evaluation batches (8 x 3-hour fields);
3. a training-only season/regime-normalized graph-energy score;
4. block-conformal p-values and OOD evaluation metrics.

Interpretation
--------------
Meteostat has no literal ground-truth OOD label. Here an OOD field means
"context-novel relative to the training anomaly regimes": its squared
standardized anomaly-feature distance to its assigned training regime center
exceeds that regime's training quantile. This label never uses graph energy.

Recommended defaults
--------------------
novelty quantile       = 0.95
calibration batch      = one day = 8 consecutive 3-hour fields
calibration batches    = clean-ID days only (0 novelty-OOD fields)
test OOD day           = at least 2/8 novelty-OOD fields (fraction >= 0.25)
conformal alpha        = 0.05

Run from repository root
------------------------
python3 -u experiments/meteostat/run_experiment_D_meteostat_ood_conformal.py \
  --experiment-b-results results/experiment_B/meteostat_context_geometry_paper \
  --output-dir results/experiment_D/meteostat_ood_conformal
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
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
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
            f"Missing {path}. Experiment D must reuse the exact Experiment-B "
            "configuration rather than silently reconstructing another one."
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
    """Load posterior-mean edge blocks for `global_train_anomaly`."""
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
    """
    Use the exact Experiment-B anomaly-regime fit and score distance to the
    assigned ordered center in its standardized feature space.
    """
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
# Graph energy and prospective season-regime normalization
# =============================================================================


def graph_energy(
    fields: Array,
    edges: Sequence[Tuple[int, int]],
    mean_weight: Array,
) -> Array:
    """
    E_t = sum_e (y_i-y_j)^T W_e (y_i-y_j) = y_t^T L(W)y_t.

    Since graph energy is linear in W, evaluating it at E[W|D] equals the
    posterior mean graph energy.
    """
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
    """
    Training-only robust z-score with fallback hierarchy:
      season x regime -> regime -> season -> global training.
    """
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
# Daily batches and block conformal calibration
# =============================================================================


def partition_labels(n: int, train_end: int, cal_end: int) -> Array:
    idx = np.arange(n)
    return np.where(
        idx < train_end,
        "train",
        np.where(idx < cal_end, "calibration", "test"),
    )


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
            "partition": partition,
            "score": np.asarray(scores, dtype=float),
            "field_ood": np.asarray(novelty_ood, dtype=bool),
            "novelty_distance2": np.asarray(novelty_distance2, dtype=float),
        }
    )
    frame["date"] = frame["time"].dt.normalize()

    rows = []
    for (part, date), group in frame.groupby(
        ["partition", "date"], sort=True
    ):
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
        rows.append(
            {
                "partition": str(part),
                "date": str(pd.Timestamp(date).date()),
                "n_fields": int(len(group)),
                "batch_nonconformity": float(group["score"].max()),
                "mean_nonconformity": float(group["score"].mean()),
                "max_novelty_distance2": float(
                    group["novelty_distance2"].max()
                ),
                "n_novelty_ood_fields": n_ood,
                "ood_fraction": float(n_ood / len(group)),
            }
        )
    return pd.DataFrame(rows)


def conformal_quantile(calibration_scores: Array, alpha: float) -> float:
    scores = np.sort(np.asarray(calibration_scores, dtype=float))
    n = len(scores)
    if n == 0:
        raise ValueError("No calibration scores.")
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)
    return float(scores[k - 1])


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
        "n_test_batches": int(len(y)),
        "n_ood_batches": int(np.sum(y == 1)),
        "n_id_batches": int(np.sum(y == 0)),
        "auroc": roc_auc_binary(y, score),
        "auprc_average_precision": average_precision_binary(y, score),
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
# Main experiment
# =============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Experiment D: block-conformal OOD diagnostic for Meteostat "
            "Experiment B"
        )
    )
    parser.add_argument(
        "--experiment-b-results",
        default="results/experiment_B/meteostat_context_geometry_paper",
    )
    parser.add_argument(
        "--output-dir",
        default="results/experiment_D/meteostat_ood_conformal",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help=(
            "Optional override only if the CSV path stored by Experiment B "
            "moved."
        ),
    )
    parser.add_argument("--novelty-quantile", type=float, default=0.95)
    parser.add_argument("--ood-batch-fraction", type=float, default=0.25)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--batch-hours", type=int, default=24)
    parser.add_argument("--minimum-group-reference", type=int, default=40)
    args = parser.parse_args()

    if not (0.5 < args.novelty_quantile < 1.0):
        raise ValueError("--novelty-quantile must lie in (0.5,1).")
    if not (0.0 < args.ood_batch_fraction <= 1.0):
        raise ValueError("--ood-batch-fraction must lie in (0,1].")
    if not (0.0 < args.alpha < 0.5):
        raise ValueError("--alpha must lie in (0,0.5).")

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
        raise FileNotFoundError(
            f"Experiment-B results not found: {b_results}"
        )

    out = Path(args.output_dir)
    if not out.is_absolute():
        out = repo_root / out
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_experiment_b_config(B, b_results)
    csv_path = resolve_csv_path(repo_root, cfg.csv_path, args.csv)
    dataset = B.load_and_prepare_meteostat(csv_path, cfg)

    # Exact Experiment-B preprocessing.
    transform = B.MeteostatSupportTransform()
    y_transformed = transform.forward(dataset.y_physical)
    train_end, cal_end = B.chronological_split_indices(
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
    partition = partition_labels(
        len(dataset.times), train_end, cal_end
    )

    # Structural score from already-fitted anomaly geometry.
    mean_weight, mean_weight_path = load_anomaly_mean_weight(b_results)
    energy = graph_energy(y_anomaly, dataset.edges, mean_weight)
    score, reference_source, reference_table = (
        normalized_graph_energy_score(
            energy=energy,
            seasons=seasons,
            regimes=regimes,
            train_end=train_end,
            minimum_reference=args.minimum_group_reference,
        )
    )

    field_table = pd.DataFrame(
        {
            "time": dataset.times,
            "partition": partition,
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
    field_table.to_csv(out / "ood_field_scores.csv", index=False)
    reference_table.to_csv(
        out / "graph_energy_training_references.csv", index=False
    )

    # Full calendar-day blocks. For 3-hour fields this is 8 fields/day.
    if args.batch_hours != 24:
        raise ValueError(
            "This implementation uses calendar-day batches; keep "
            "--batch-hours=24."
        )
    if args.batch_hours % cfg.sampling_hours != 0:
        raise ValueError(
            "--batch-hours must be divisible by Experiment-B sampling_hours."
        )
    fields_per_batch = args.batch_hours // cfg.sampling_hours

    batches = make_daily_batches(
        times=dataset.times,
        partition=partition,
        scores=score,
        novelty_ood=field_ood,
        novelty_distance2=novelty_distance2,
        expected_per_day=fields_per_batch,
        sampling_hours=cfg.sampling_hours,
    )

    # Calibrate only on independently labelled clean-ID days.
    cal_batches = batches[
        (batches["partition"] == "calibration")
        & (batches["n_novelty_ood_fields"] == 0)
    ].copy()
    test_batches = batches[
        batches["partition"] == "test"
    ].copy()

    if len(cal_batches) == 0:
        raise RuntimeError("No clean-ID calibration batches remain.")

    minimum_for_alpha = int(math.ceil(1.0 / args.alpha) - 1)
    if len(cal_batches) < minimum_for_alpha:
        print(
            "WARNING: only "
            f"{len(cal_batches)} clean-ID calibration batches remain; "
            f"at alpha={args.alpha:.3f}, at least {minimum_for_alpha} "
            "are needed for a p-value as small as alpha."
        )

    cal_scores = cal_batches["batch_nonconformity"].to_numpy(dtype=float)
    qhat = conformal_quantile(cal_scores, args.alpha)

    test_batches["ood_label"] = (
        test_batches["ood_fraction"] >= args.ood_batch_fraction
    ).astype(int)
    pvalues = conformal_p_values(
        cal_scores,
        test_batches["batch_nonconformity"].to_numpy(dtype=float),
    )
    test_batches["conformal_p_value"] = pvalues
    test_batches["conformal_anomaly_score"] = -np.log10(
        np.maximum(pvalues, 1e-300)
    )
    test_batches["alarm_alpha"] = pvalues <= args.alpha
    test_batches["conformal_qhat"] = qhat
    test_batches["alpha"] = args.alpha

    cal_batches["used_for_conformal_calibration"] = True
    cal_batches["conformal_qhat"] = qhat
    cal_batches["alpha"] = args.alpha

    cal_batches.to_csv(
        out / "ood_calibration_batches.csv", index=False
    )
    test_batches.to_csv(out / "ood_test_batches.csv", index=False)

    metrics = classification_metrics(
        y_true=test_batches["ood_label"].to_numpy(dtype=int),
        score=test_batches["batch_nonconformity"].to_numpy(dtype=float),
        alarm=test_batches["alarm_alpha"].to_numpy(dtype=bool),
    )
    metrics.update(
        {
            "alpha": float(args.alpha),
            "novelty_quantile": float(args.novelty_quantile),
            "ood_batch_fraction": float(args.ood_batch_fraction),
            "batch_hours": int(args.batch_hours),
            "fields_per_batch": int(fields_per_batch),
            "n_clean_id_calibration_batches": int(len(cal_batches)),
            "conformal_qhat": float(qhat),
            "minimum_attainable_p_value": float(
                1.0 / (len(cal_batches) + 1.0)
            ),
            "median_p_value_id_test": (
                float(
                    np.median(
                        test_batches.loc[
                            test_batches["ood_label"] == 0,
                            "conformal_p_value",
                        ]
                    )
                )
                if np.any(test_batches["ood_label"] == 0)
                else float("nan")
            ),
            "median_p_value_ood_test": (
                float(
                    np.median(
                        test_batches.loc[
                            test_batches["ood_label"] == 1,
                            "conformal_p_value",
                        ]
                    )
                )
                if np.any(test_batches["ood_label"] == 1)
                else float("nan")
            ),
        }
    )
    pd.DataFrame([metrics]).to_csv(
        out / "ood_evaluation_metrics.csv", index=False
    )

    pd.DataFrame(
        [
            {
                "anomaly_regime_index": int(regime),
                "training_novelty_quantile": float(args.novelty_quantile),
                "distance2_threshold": float(threshold),
                "n_training_fields": int(
                    np.sum(regimes[:train_end] == regime)
                ),
            }
            for regime, threshold in sorted(novelty_thresholds.items())
        ]
    ).to_csv(out / "ood_novelty_thresholds.csv", index=False)

    summary = {
        "experiment": "D_meteostat_block_conformal_ood",
        "experiment_b_results": str(b_results),
        "global_anomaly_mean_weight_file": str(mean_weight_path),
        "csv": str(csv_path),
        "field_split": {
            "train_fields": int(train_end),
            "calibration_fields": int(cal_end - train_end),
            "test_fields": int(len(dataset.times) - cal_end),
        },
        "ood_definition": {
            "label_source": (
                "squared standardized anomaly-feature distance to assigned "
                "training-fitted regime center"
            ),
            "novelty_quantile_by_training_regime": float(
                args.novelty_quantile
            ),
            "batch_ood_rule": (
                f"ood_fraction >= {args.ood_batch_fraction}"
            ),
            "circularity_guard": (
                "OOD labels do not use graph energy or conformal p-values."
            ),
        },
        "nonconformity": {
            "field_score": (
                "training-only season-regime normalized robust z-score of "
                "posterior-mean anomaly graph energy"
            ),
            "batch_score": (
                "maximum field score within a complete calendar day"
            ),
            "calibration_batches": (
                "complete calibration days containing zero novelty-OOD fields"
            ),
            "alpha": float(args.alpha),
            "qhat": float(qhat),
            "n_calibration_batches": int(len(cal_batches)),
        },
        "metrics": metrics,
        "validity_note": (
            "Daily blocking mitigates within-day serial dependence, but a "
            "formal split-conformal guarantee still requires an appropriate "
            "exchangeability/stationarity condition for ID calibration and "
            "ID test batches. Under temporal drift, report the ID false-alarm "
            "rate as an empirical calibration diagnostic rather than a theorem."
        ),
    }
    write_json(out / "ood_summary.json", summary)

    print("\nExperiment D complete")
    print("---------------------")
    print(
        f"fields train/cal/test = {train_end}/"
        f"{cal_end-train_end}/{len(dataset.times)-cal_end}"
    )
    print(
        f"clean ID calibration days = {len(cal_batches)}, "
        f"qhat={qhat:.4f}, min p={1/(len(cal_batches)+1):.4f}"
    )
    print(
        f"test days: ID={metrics['n_id_batches']}, "
        f"OOD={metrics['n_ood_batches']}"
    )
    print(
        f"AUROC={metrics['auroc']:.3f}, "
        f"AUPRC={metrics['auprc_average_precision']:.3f}, "
        f"TPR@alpha={metrics['sensitivity_recall']:.3f}, "
        f"FPR@alpha={metrics['false_positive_rate_id']:.3f}"
    )
    print(f"outputs: {out.resolve()}")


if __name__ == "__main__":
    main()
