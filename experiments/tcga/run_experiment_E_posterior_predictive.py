#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experiment E-P: full graph-posterior predictive scoring for TCGA-BRCA
====================================================================

This script is a post-processing extension of the PP-ready Experiment E.
It NEVER reruns MCMC.  It consumes the posterior edge-weight draws saved
inside each leakage-free outer fold and compares three patient scores:

1. Posterior-mean structural energy
       S_energy(z) = z^T Qbar_A z.

2. Plug-in Gaussian surprisal under Qbar_A
       S_plugin(z)
       = -log N(z; 0, Qbar_A^{-1}).
   Within an outer fold this is an affine transformation of S_energy, so
   its ranking should be identical.  This is a numerical sanity check.

3. Full graph-posterior predictive surprisal
       S_PP(z)
       = -log [ E_{W|D_ref} N(z; 0, Q_A(W)^{-1}) ],
   approximated by the retained posterior draws with a stable log-sum-exp.

The score is fit/frozen using ER-positive reference-training patients only.
A separate clean ER-positive calibration set produces split-conformal
compatibility p-values.  Held-out ER-positive and ER-negative patients are
used only for out-of-fold evaluation.

The posterior predictive score integrates over the WHOLE graph posterior and
therefore is not reducible to the posterior mean edge weights.

Required PP-ready Experiment E fold artifacts
---------------------------------------------
fold_XX/
    fold_indices.npz
    training_only_normalization.csv
    scalar_edge_lifts.npz
    posterior_weight_draws.npz
    reference_geometry.npz
    fold_summary.json

The modified Experiment E script supplied with this file creates all of them.

Default input
-------------
results/experiment_E/scalar_outer_crossfit_paper_pp_ready

Default output
--------------
results/experiment_E/posterior_predictive_paper

Main outputs
------------
posterior_predictive_oof_predictions.csv
posterior_predictive_main_metrics.csv
posterior_predictive_fold_metrics.csv
posterior_predictive_score_comparison.csv
posterior_predictive_paired_bootstrap.csv
posterior_predictive_alpha_sensitivity.csv
posterior_predictive_mc_stability.csv
posterior_predictive_summary.json

Run
---
python3 -u experiments/tcga/run_experiment_E_posterior_predictive.py

or explicitly:

caffeinate -i python3 -u experiments/tcga/run_experiment_E_posterior_predictive.py \
    --e-results-dir results/experiment_E/scalar_outer_crossfit_paper_pp_ready \
    --output-dir results/experiment_E/posterior_predictive_paper
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd


Array = np.ndarray
BUILD = "E_POSTERIOR_PREDICTIVE_V1_20260903"
DEFAULT_ALPHA_GRID = (0.025, 0.05, 0.075, 0.10, 0.15, 0.20)
DEFAULT_MC_GRID = "500,1000,2000,4000,8000,16000,all"


# =============================================================================
# Repository discovery
# =============================================================================

def find_repo_root(start: Path) -> Path:
    for p in (start.resolve(), *start.resolve().parents):
        if (p / "src" / "gene_module_conemala_core.py").exists():
            return p
    raise FileNotFoundError(
        "Could not locate repository root containing "
        "src/gene_module_conemala_core.py."
    )


try:
    START = Path(__file__).resolve().parent
except NameError:
    START = Path.cwd()

REPO_ROOT = find_repo_root(START)
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import gene_module_conemala_core as core
import tcga_brca_data as data


# =============================================================================
# Utilities
# =============================================================================

def json_safe(x):
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return json_safe(x.item())
    if isinstance(x, Path):
        return str(x)
    if x is pd.NA:
        return None
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def write_json(path: Path, obj: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(dict(obj)), f, indent=2, sort_keys=True)


def parse_float_grid(text: str) -> Tuple[float, ...]:
    vals = tuple(float(x.strip()) for x in text.split(",") if x.strip())
    if not vals or any((v <= 0.0) or (v >= 1.0) for v in vals):
        raise argparse.ArgumentTypeError("all alpha values must lie in (0,1)")
    return vals


def parse_mc_grid(text: str) -> Tuple[str, ...]:
    vals = tuple(x.strip().lower() for x in text.split(",") if x.strip())
    if not vals:
        raise argparse.ArgumentTypeError("MC grid cannot be empty")
    for v in vals:
        if v == "all":
            continue
        try:
            n = int(v)
        except ValueError as e:
            raise argparse.ArgumentTypeError(
                f"invalid MC grid entry {v!r}"
            ) from e
        if n < 4:
            raise argparse.ArgumentTypeError(
                "MC draw counts must be at least 4"
            )
    return vals


def robust_fit(s: Array) -> Tuple[float, float]:
    s = np.asarray(s, dtype=float)
    center = float(np.median(s))
    mad = float(np.median(np.abs(s - center)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = float(np.std(s, ddof=1))
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = 1.0
    return center, scale


def robust_apply(s: Array, center: float, scale: float) -> Array:
    return (np.asarray(s, dtype=float) - float(center)) / float(scale)


def qscore(z: Array, q: Array) -> Array:
    z = np.asarray(z, dtype=float)
    q = np.asarray(q, dtype=float)
    return np.einsum("ni,ij,nj->n", z, q, z)


def row_logsumexp(a: Array) -> Array:
    """
    Stable logsumexp along axis 1 of a 2D array.
    """
    a = np.asarray(a, dtype=float)
    m = np.max(a, axis=1)
    return m + np.log(np.sum(np.exp(a - m[:, None]), axis=1))


def spearman_corr(x: Array, y: Array) -> float:
    rx = pd.Series(np.asarray(x, dtype=float)).rank(method="average").to_numpy()
    ry = pd.Series(np.asarray(y, dtype=float)).rank(method="average").to_numpy()
    if np.std(rx) <= 0 or np.std(ry) <= 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


# =============================================================================
# Metrics
# =============================================================================

def auc(y: Array, s: Array) -> float:
    """
    Empirical AUROC with ER-negative/OOD as positive class.
    """
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float(np.mean(d > 0.0) + 0.5 * np.mean(d == 0.0))


def ap(y: Array, s: Array) -> float:
    """
    Average precision / AUPRC for ER-negative/OOD as positive class.
    """
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    npos = int(np.sum(y == 1))
    if npos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys == 1)
    fp = np.cumsum(ys == 0)
    precision = tp / np.maximum(tp + fp, 1)
    return float(np.sum(precision[ys == 1]) / npos)


def conformal_p(cal: Array, qry: Array) -> Array:
    cal = np.asarray(cal, dtype=float)
    qry = np.asarray(qry, dtype=float)
    return (
        1.0
        + np.sum(cal[:, None] >= qry[None, :], axis=0)
    ) / (len(cal) + 1.0)


def classify(y: Array, p: Array, alpha: float) -> Dict[str, object]:
    y = np.asarray(y, dtype=int)
    pred = (np.asarray(p, dtype=float) <= float(alpha)).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "tpr": tp / (tp + fn) if tp + fn else float("nan"),
        "fpr": fp / (fp + tn) if fp + tn else float("nan"),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
    }


def wilson(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    ph = k / n
    z2 = z * z
    den = 1.0 + z2 / n
    center = (ph + z2 / (2.0 * n)) / den
    half = (
        z
        * math.sqrt(ph * (1.0 - ph) / n + z2 / (4.0 * n * n))
        / den
    )
    return max(0.0, center - half), min(1.0, center + half)


def paired_bootstrap(
    y: Array,
    score_map: Mapping[str, Array],
    *,
    B: int,
    seed: int,
    pp_name: str = "posterior_predictive",
    energy_name: str = "energy",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    One common stratified bootstrap for every score.  This yields both
    score-specific CIs and paired CIs for PP - energy improvements.
    """
    y = np.asarray(y, dtype=int)
    scores = {
        str(k): np.asarray(v, dtype=float)
        for k, v in score_map.items()
    }
    i0 = np.flatnonzero(y == 0)
    i1 = np.flatnonzero(y == 1)
    rng = np.random.default_rng(seed)

    auc_draws = {k: np.empty(B, dtype=float) for k in scores}
    ap_draws = {k: np.empty(B, dtype=float) for k in scores}

    for b in range(B):
        idx = np.r_[
            rng.choice(i0, len(i0), replace=True),
            rng.choice(i1, len(i1), replace=True),
        ]
        yb = y[idx]
        for k, s in scores.items():
            auc_draws[k][b] = auc(yb, s[idx])
            ap_draws[k][b] = ap(yb, s[idx])

    ci_rows = []
    for k in scores:
        ci_rows.append(
            {
                "score": k,
                "auroc_ci95_low": float(np.quantile(auc_draws[k], 0.025)),
                "auroc_ci95_high": float(np.quantile(auc_draws[k], 0.975)),
                "auprc_ci95_low": float(np.quantile(ap_draws[k], 0.025)),
                "auprc_ci95_high": float(np.quantile(ap_draws[k], 0.975)),
            }
        )

    delta_auc = auc_draws[pp_name] - auc_draws[energy_name]
    delta_ap = ap_draws[pp_name] - ap_draws[energy_name]
    delta = pd.DataFrame(
        [
            {
                "comparison": f"{pp_name} minus {energy_name}",
                "delta_auroc": auc(y, scores[pp_name]) - auc(y, scores[energy_name]),
                "delta_auroc_ci95_low": float(np.quantile(delta_auc, 0.025)),
                "delta_auroc_ci95_high": float(np.quantile(delta_auc, 0.975)),
                "bootstrap_prob_delta_auroc_gt_0": float(np.mean(delta_auc > 0.0)),
                "delta_auprc": ap(y, scores[pp_name]) - ap(y, scores[energy_name]),
                "delta_auprc_ci95_low": float(np.quantile(delta_ap, 0.025)),
                "delta_auprc_ci95_high": float(np.quantile(delta_ap, 0.975)),
                "bootstrap_prob_delta_auprc_gt_0": float(np.mean(delta_ap > 0.0)),
            }
        ]
    )
    return pd.DataFrame(ci_rows), delta


# =============================================================================
# Posterior-predictive calculations
# =============================================================================

def interleave_chain_draws(weights_by_chain: Array) -> Array:
    """
    (chains, retained, edges) -> (chains*retained, edges), interleaving chains
    at each retained iteration.  Prefixes therefore remain approximately
    balanced across chains for MC-stability audits.
    """
    w = np.asarray(weights_by_chain, dtype=float)
    if w.ndim != 3:
        raise ValueError(
            f"weights_by_chain must be 3D, got shape {w.shape}"
        )
    if np.any(~np.isfinite(w)) or np.any(w <= 0.0):
        raise RuntimeError("Posterior weights must be finite and positive.")
    return np.transpose(w, (1, 0, 2)).reshape(-1, w.shape[2])


def logdet_precision_draws(
    weights: Array,
    b_vectors: Array,
    rho: float,
    p: int,
    *,
    batch_size: int = 4096,
) -> Array:
    """
    Compute log det Q_m for

        Q_m = rho I_p + B^T diag(w_m) B,

    using the matrix determinant lemma in the E x E edge space:

        det(Q_m)
        = rho^p det[I_E + rho^{-1} D_m^{1/2}(B B^T)D_m^{1/2}].

    For Experiment E, E=10 and p=15.
    """
    w = np.asarray(weights, dtype=float)
    B = np.asarray(b_vectors, dtype=float)
    if rho <= 0.0:
        raise ValueError("rho must be positive")
    if B.ndim != 2 or B.shape[0] != w.shape[1] or B.shape[1] != p:
        raise ValueError(
            f"incompatible weights/B shapes: weights={w.shape}, B={B.shape}, p={p}"
        )

    gram = B @ B.T
    eye = np.eye(B.shape[0], dtype=float)
    out = np.empty(w.shape[0], dtype=float)

    for start in range(0, w.shape[0], batch_size):
        stop = min(start + batch_size, w.shape[0])
        sw = np.sqrt(w[start:stop])
        mats = (
            eye[None, :, :]
            + (
                sw[:, :, None]
                * gram[None, :, :]
                * sw[:, None, :]
            ) / rho
        )
        sign, ld_small = np.linalg.slogdet(mats)
        if np.any(sign <= 0) or np.any(~np.isfinite(ld_small)):
            raise RuntimeError(
                f"Nonpositive determinant encountered for posterior draws "
                f"{start}:{stop}."
            )
        out[start:stop] = p * math.log(rho) + ld_small

    return out


def posterior_predictive_surprisal(
    z: Array,
    weights: Array,
    logdet_q: Array,
    b_vectors: Array,
    rho: float,
    *,
    patient_batch_size: int = 64,
) -> Tuple[Array, Array]:
    """
    Return:
      S_PP(z) = -log mean_m N(z;0,Q_m^{-1}),
      mixture_effective_draw_count(z).

    The latter is
      exp(2*LSE(log p_m) - LSE(2 log p_m)),
    i.e. 1/sum normalized_mixture_weight_m^2.  It diagnoses whether the
    predictive mixture for a patient is dominated by only a few posterior
    graph draws.  It is NOT an MCMC ESS diagnostic.
    """
    z = np.asarray(z, dtype=float)
    w = np.asarray(weights, dtype=float)
    ld = np.asarray(logdet_q, dtype=float)
    B = np.asarray(b_vectors, dtype=float)

    if z.ndim != 2:
        raise ValueError("z must be a 2D patient-by-feature matrix")
    if len(ld) != len(w):
        raise ValueError("logdet_q and weights must contain the same draws")

    n, p = z.shape
    projections_sq = (z @ B.T) ** 2
    base = rho * np.sum(z * z, axis=1)
    constant = 0.5 * p * math.log(2.0 * math.pi)
    log_m = math.log(len(w))

    surprisal = np.empty(n, dtype=float)
    mix_eff = np.empty(n, dtype=float)

    for start in range(0, n, patient_batch_size):
        stop = min(start + patient_batch_size, n)
        energy = (
            base[start:stop, None]
            + projections_sq[start:stop] @ w.T
        )
        logpdf = (
            0.5 * ld[None, :]
            - 0.5 * energy
            - constant
        )
        lse = row_logsumexp(logpdf)
        lse2 = row_logsumexp(2.0 * logpdf)

        surprisal[start:stop] = -(lse - log_m)
        eff = np.exp(np.minimum(2.0 * lse - lse2, math.log(len(w))))
        mix_eff[start:stop] = np.clip(eff, 1.0, float(len(w)))

    return surprisal, mix_eff


def plugin_surprisal(z: Array, qbar: Array) -> Array:
    z = np.asarray(z, dtype=float)
    qbar = np.asarray(qbar, dtype=float)
    sign, ld = np.linalg.slogdet(qbar)
    if sign <= 0:
        raise RuntimeError("Qbar is not positive definite.")
    p = z.shape[1]
    return (
        0.5 * qscore(z, qbar)
        - 0.5 * float(ld)
        + 0.5 * p * math.log(2.0 * math.pi)
    )


# =============================================================================
# One outer fold
# =============================================================================

def load_normalized_panel(panel, fold_dir: Path) -> Array:
    norm = pd.read_csv(fold_dir / "training_only_normalization.csv")
    required = {"gene", "reference_train_mean", "reference_train_sd"}
    if not required.issubset(norm.columns):
        raise KeyError(
            f"{fold_dir}/training_only_normalization.csv lacks {required}"
        )

    expected_genes = [str(g) for g in core.GENES]
    got_genes = norm["gene"].astype(str).tolist()
    if got_genes != expected_genes:
        raise RuntimeError(
            "Gene order in saved normalization does not match core.GENES.\n"
            f"saved={got_genes}\nexpected={expected_genes}"
        )

    mu = norm["reference_train_mean"].to_numpy(float)
    sd = norm["reference_train_sd"].to_numpy(float)
    if np.any(sd <= 1e-12):
        raise RuntimeError("Invalid saved training SD.")

    raw = np.asarray(panel.raw_expression, dtype=float)
    if raw.shape[1] != len(mu):
        raise RuntimeError(
            f"Raw expression width {raw.shape[1]} != saved normalization width {len(mu)}"
        )
    return (raw - mu[None, :]) / sd[None, :]


def fold_score_bundle(
    *,
    fold_no: int,
    fold_dir: Path,
    panel,
    old_oof: pd.DataFrame,
    alpha: float,
    mc_grid: Sequence[str],
    patient_batch_size: int,
    logdet_batch_size: int,
    fold_output_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """
    Returns
    -------
    test_predictions,
    fold_metric_rows,
    mc_patient_rows,
    fold_summary
    """
    required = [
        fold_dir / "fold_indices.npz",
        fold_dir / "training_only_normalization.csv",
        fold_dir / "scalar_edge_lifts.npz",
        fold_dir / "posterior_weight_draws.npz",
        fold_dir / "reference_geometry.npz",
        fold_dir / "fold_summary.json",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Experiment E is not PP-ready. Missing:\n  "
            + "\n  ".join(missing)
        )

    with (fold_dir / "fold_summary.json").open("r", encoding="utf-8") as f:
        e_summary = json.load(f)

    if not bool(e_summary.get("posterior_draws_saved", False)):
        raise RuntimeError(
            f"Fold {fold_no} summary does not declare saved posterior draws. "
            "Run the modified PP-ready Experiment E first."
        )

    rho = float(e_summary["rho"])

    split = np.load(fold_dir / "fold_indices.npz", allow_pickle=False)
    train = np.asarray(split["reference_train_idx"], dtype=int)
    cal = np.asarray(split["calibration_idx"], dtype=int)
    tid = np.asarray(split["test_id_idx"], dtype=int)
    tood = np.asarray(split["test_ood_idx"], dtype=int)

    # Hard role-separation audit.
    role_sets = [train, cal, tid, tood]
    for i in range(len(role_sets)):
        for j in range(i + 1, len(role_sets)):
            if np.intersect1d(role_sets[i], role_sets[j]).size:
                raise RuntimeError(
                    f"Fold {fold_no}: saved split has role overlap."
                )

    z = load_normalized_panel(panel, fold_dir)
    p = z.shape[1]

    lifts = np.load(fold_dir / "scalar_edge_lifts.npz", allow_pickle=False)
    B = np.asarray(lifts["b_vectors"], dtype=float)
    if B.shape[1] != p:
        raise RuntimeError(
            f"Fold {fold_no}: saved b_vectors have shape {B.shape}, p={p}"
        )

    draw_npz = np.load(
        fold_dir / "posterior_weight_draws.npz",
        allow_pickle=False,
    )
    weights_by_chain = np.asarray(
        draw_npz["weights_by_chain"],
        dtype=float,
    )
    weights = interleave_chain_draws(weights_by_chain)

    if weights.shape[1] != B.shape[0]:
        raise RuntimeError(
            f"Fold {fold_no}: {weights.shape[1]} posterior edges but "
            f"{B.shape[0]} lift vectors."
        )

    geom = np.load(fold_dir / "reference_geometry.npz", allow_pickle=False)
    qbar = np.asarray(geom["posterior_mean_precision"], dtype=float)
    meanw_saved = np.asarray(geom["posterior_mean_weights"], dtype=float)
    meanw_draws = np.mean(weights, axis=0)
    max_meanw_error = float(np.max(np.abs(meanw_saved - meanw_draws)))
    if max_meanw_error > 1e-10:
        raise RuntimeError(
            f"Fold {fold_no}: posterior mean weights do not match saved draws; "
            f"max error={max_meanw_error:.3e}"
        )

    # Audit Qbar against the saved b-vectors and saved posterior mean weights.
    qbar_rebuilt = rho * np.eye(p)
    for e in range(B.shape[0]):
        qbar_rebuilt += meanw_saved[e] * np.outer(B[e], B[e])
    max_qbar_error = float(np.max(np.abs(qbar - qbar_rebuilt)))
    if max_qbar_error > 1e-9:
        raise RuntimeError(
            f"Fold {fold_no}: Qbar does not match saved lifts/weights; "
            f"max error={max_qbar_error:.3e}"
        )

    print(
        f"\nFold {fold_no}: "
        f"{weights_by_chain.shape[0]} chains x "
        f"{weights_by_chain.shape[1]} retained = {len(weights)} draws"
    )

    t0 = time.perf_counter()
    logdet_all = logdet_precision_draws(
        weights,
        B,
        rho,
        p,
        batch_size=logdet_batch_size,
    )
    print(
        f"  logdet audit complete in {time.perf_counter()-t0:.1f}s; "
        f"range=[{logdet_all.min():.3f},{logdet_all.max():.3f}]"
    )

    test_idx = np.r_[tid, tood]
    y_test = np.r_[
        np.zeros(len(tid), dtype=int),
        np.ones(len(tood), dtype=int),
    ]

    # ------------------------------------------------------------------
    # Score 1: current posterior-mean energy.
    # ------------------------------------------------------------------
    energy_train_raw = qscore(z[train], qbar)
    energy_cal_raw = qscore(z[cal], qbar)
    energy_test_raw = qscore(z[test_idx], qbar)
    ec, es = robust_fit(energy_train_raw)
    energy_cal = robust_apply(energy_cal_raw, ec, es)
    energy_test = robust_apply(energy_test_raw, ec, es)
    energy_p = conformal_p(energy_cal, energy_test)

    # ------------------------------------------------------------------
    # Score 2: plug-in Gaussian surprisal under Qbar.
    # Must have the same within-fold ranking as energy.
    # ------------------------------------------------------------------
    plug_train_raw = plugin_surprisal(z[train], qbar)
    plug_cal_raw = plugin_surprisal(z[cal], qbar)
    plug_test_raw = plugin_surprisal(z[test_idx], qbar)
    pc, ps = robust_fit(plug_train_raw)
    plug_cal = robust_apply(plug_cal_raw, pc, ps)
    plug_test = robust_apply(plug_test_raw, pc, ps)
    plug_p = conformal_p(plug_cal, plug_test)

    max_energy_plugin_scaled_error = float(
        np.max(np.abs(energy_test - plug_test))
    )
    if max_energy_plugin_scaled_error > 1e-9:
        raise RuntimeError(
            f"Fold {fold_no}: plug-in surprisal is not an affine copy of "
            f"energy after robust scaling; max error="
            f"{max_energy_plugin_scaled_error:.3e}"
        )

    # ------------------------------------------------------------------
    # Score 3: full posterior-predictive surprisal.
    # ------------------------------------------------------------------
    pp_train_raw, pp_train_eff = posterior_predictive_surprisal(
        z[train],
        weights,
        logdet_all,
        B,
        rho,
        patient_batch_size=patient_batch_size,
    )
    pp_cal_raw, pp_cal_eff = posterior_predictive_surprisal(
        z[cal],
        weights,
        logdet_all,
        B,
        rho,
        patient_batch_size=patient_batch_size,
    )
    pp_test_raw, pp_test_eff = posterior_predictive_surprisal(
        z[test_idx],
        weights,
        logdet_all,
        B,
        rho,
        patient_batch_size=patient_batch_size,
    )

    ppc, pps = robust_fit(pp_train_raw)
    pp_cal = robust_apply(pp_cal_raw, ppc, pps)
    pp_test = robust_apply(pp_test_raw, ppc, pps)
    pp_p = conformal_p(pp_cal, pp_test)

    # ------------------------------------------------------------------
    # Audit recomputed current score against the completed Experiment E.
    # ------------------------------------------------------------------
    existing = old_oof[old_oof["fold"] == fold_no].copy()
    existing = existing.set_index("cohort_index")
    existing_scaled = np.array(
        [
            float(existing.loc[i, "scaled_mapped_precision_energy"])
            for i in test_idx
        ]
    )
    existing_p = np.array(
        [
            float(existing.loc[i, "conformal_pvalue"])
            for i in test_idx
        ]
    )
    max_existing_energy_error = float(
        np.max(np.abs(existing_scaled - energy_test))
    )
    max_existing_p_error = float(np.max(np.abs(existing_p - energy_p)))
    if max_existing_energy_error > 1e-8 or max_existing_p_error > 1e-12:
        raise RuntimeError(
            f"Fold {fold_no}: recomputed energy score does not reproduce "
            f"Experiment E. score error={max_existing_energy_error:.3e}, "
            f"p-value error={max_existing_p_error:.3e}"
        )

    # Save reference/calibration score details for audit.
    fold_output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "cohort_index": train,
            "energy_raw": energy_train_raw,
            "plugin_surprisal_raw": plug_train_raw,
            "posterior_predictive_surprisal_raw": pp_train_raw,
            "posterior_predictive_mixture_effective_draws": pp_train_eff,
        }
    ).to_csv(
        fold_output_dir / "posterior_predictive_reference_train_scores.csv",
        index=False,
    )

    pd.DataFrame(
        {
            "cohort_index": cal,
            "energy_raw": energy_cal_raw,
            "energy_scaled": energy_cal,
            "plugin_surprisal_raw": plug_cal_raw,
            "plugin_surprisal_scaled": plug_cal,
            "posterior_predictive_surprisal_raw": pp_cal_raw,
            "posterior_predictive_surprisal_scaled": pp_cal,
            "posterior_predictive_mixture_effective_draws": pp_cal_eff,
        }
    ).to_csv(
        fold_output_dir / "posterior_predictive_calibration_scores.csv",
        index=False,
    )

    pred = pd.DataFrame(
        {
            "fold": fold_no,
            "cohort_index": test_idx,
            "sample_id": [str(panel.sample_ids[i]) for i in test_idx],
            "patient_id": [
                str(panel.patient_ids[i])
                if hasattr(panel, "patient_ids")
                else str(panel.sample_ids[i])
                for i in test_idx
            ],
            "er_context": [
                "ER-positive" if yy == 0 else "ER-negative"
                for yy in y_test
            ],
            "ood_label": y_test,
            "energy_raw": energy_test_raw,
            "energy_scaled": energy_test,
            "energy_conformal_pvalue": energy_p,
            "energy_alarm": (energy_p <= alpha).astype(int),
            "plugin_surprisal_raw": plug_test_raw,
            "plugin_surprisal_scaled": plug_test,
            "plugin_conformal_pvalue": plug_p,
            "plugin_alarm": (plug_p <= alpha).astype(int),
            "posterior_predictive_surprisal_raw": pp_test_raw,
            "posterior_predictive_surprisal_scaled": pp_test,
            "posterior_predictive_conformal_pvalue": pp_p,
            "posterior_predictive_alarm": (pp_p <= alpha).astype(int),
            "posterior_predictive_mixture_effective_draws": pp_test_eff,
            "posterior_draw_count": len(weights),
        }
    ).sort_values("cohort_index").reset_index(drop=True)
    pred.to_csv(
        fold_output_dir / "posterior_predictive_test_predictions.csv",
        index=False,
    )

    # Fold-level metrics for all three scores.
    fold_metric_rows = []
    score_items = [
        ("energy", energy_test, energy_p),
        ("plugin", plug_test, plug_p),
        ("posterior_predictive", pp_test, pp_p),
    ]
    for score_name, score, pv in score_items:
        cl = classify(y_test, pv, alpha)
        fold_metric_rows.append(
            {
                "fold": fold_no,
                "score": score_name,
                "n_test_er_positive": len(tid),
                "n_test_er_negative": len(tood),
                "auroc": auc(y_test, score),
                "auprc": ap(y_test, score),
                **cl,
            }
        )

    # ------------------------------------------------------------------
    # Monte Carlo stability: balanced prefixes of interleaved chain draws.
    # We store test scores for later pooled summaries.
    # ------------------------------------------------------------------
    mc_rows = []
    if mc_grid:
        requested = []
        for item in mc_grid:
            if item == "all":
                requested.append(len(weights))
            else:
                requested.append(min(int(item), len(weights)))
        requested = sorted(set(requested))

        for M in requested:
            if M == len(weights):
                mc_score = pp_test
            else:
                wM = weights[:M]
                ldM = logdet_all[:M]
                train_M, _ = posterior_predictive_surprisal(
                    z[train], wM, ldM, B, rho,
                    patient_batch_size=patient_batch_size,
                )
                cal_M, _ = posterior_predictive_surprisal(
                    z[cal], wM, ldM, B, rho,
                    patient_batch_size=patient_batch_size,
                )
                test_M, _ = posterior_predictive_surprisal(
                    z[test_idx], wM, ldM, B, rho,
                    patient_batch_size=patient_batch_size,
                )
                cM, sM = robust_fit(train_M)
                # Calibration is intentionally computed as part of the same
                # frozen-score construction even though ranking stability below
                # uses only test scores.
                _ = robust_apply(cal_M, cM, sM)
                mc_score = robust_apply(test_M, cM, sM)

            for idx_i, score_i in zip(test_idx, mc_score):
                mc_rows.append(
                    {
                        "fold": fold_no,
                        "cohort_index": int(idx_i),
                        "posterior_draw_count": int(M),
                        "posterior_predictive_scaled": float(score_i),
                    }
                )

    fold_summary = {
        "fold": fold_no,
        "rho": rho,
        "p": p,
        "n_edges": int(B.shape[0]),
        "n_reference_train": int(len(train)),
        "n_calibration": int(len(cal)),
        "n_test_er_positive": int(len(tid)),
        "n_test_er_negative": int(len(tood)),
        "n_chains": int(weights_by_chain.shape[0]),
        "retained_per_chain": int(weights_by_chain.shape[1]),
        "posterior_draw_count": int(len(weights)),
        "max_posterior_mean_weight_reconstruction_error": max_meanw_error,
        "max_qbar_reconstruction_error": max_qbar_error,
        "max_energy_plugin_scaled_error": max_energy_plugin_scaled_error,
        "max_existing_energy_score_error": max_existing_energy_error,
        "max_existing_conformal_pvalue_error": max_existing_p_error,
        "pp_train_mixture_effective_draws_median": float(
            np.median(pp_train_eff)
        ),
        "pp_cal_mixture_effective_draws_median": float(
            np.median(pp_cal_eff)
        ),
        "pp_test_mixture_effective_draws_median": float(
            np.median(pp_test_eff)
        ),
        "pp_test_mixture_effective_draws_min": float(
            np.min(pp_test_eff)
        ),
        "energy_pp_spearman_test": spearman_corr(
            energy_test, pp_test
        ),
    }
    write_json(
        fold_output_dir / "posterior_predictive_fold_summary.json",
        fold_summary,
    )

    return (
        pred,
        pd.DataFrame(fold_metric_rows),
        pd.DataFrame(mc_rows),
        fold_summary,
    )


# =============================================================================
# Aggregate results
# =============================================================================

def aggregate_main(
    oof: pd.DataFrame,
    *,
    alpha: float,
    bootstrap_reps: int,
    bootstrap_seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y = oof["ood_label"].to_numpy(int)

    scores = {
        "energy": oof["energy_scaled"].to_numpy(float),
        "plugin": oof["plugin_surprisal_scaled"].to_numpy(float),
        "posterior_predictive": oof[
            "posterior_predictive_surprisal_scaled"
        ].to_numpy(float),
    }
    pvalues = {
        "energy": oof["energy_conformal_pvalue"].to_numpy(float),
        "plugin": oof["plugin_conformal_pvalue"].to_numpy(float),
        "posterior_predictive": oof[
            "posterior_predictive_conformal_pvalue"
        ].to_numpy(float),
    }

    ci_table, delta_table = paired_bootstrap(
        y,
        scores,
        B=bootstrap_reps,
        seed=bootstrap_seed,
    )
    ci_lookup = ci_table.set_index("score")

    rows = []
    n_ood = int(np.sum(y == 1))
    n_id = int(np.sum(y == 0))

    for name in ("energy", "plugin", "posterior_predictive"):
        cl = classify(y, pvalues[name], alpha)
        tci = wilson(int(cl["tp"]), n_ood)
        fci = wilson(int(cl["fp"]), n_id)
        ci = ci_lookup.loc[name]

        rows.append(
            {
                "build": BUILD,
                "score": name,
                "n_total": int(len(y)),
                "n_er_positive_id": n_id,
                "n_er_negative_ood": n_ood,
                "primary_alpha": float(alpha),
                "auroc": auc(y, scores[name]),
                "auroc_ci95_low": float(ci["auroc_ci95_low"]),
                "auroc_ci95_high": float(ci["auroc_ci95_high"]),
                "auprc": ap(y, scores[name]),
                "auprc_ci95_low": float(ci["auprc_ci95_low"]),
                "auprc_ci95_high": float(ci["auprc_ci95_high"]),
                "tpr": cl["tpr"],
                "tpr_wilson95_low": tci[0],
                "tpr_wilson95_high": tci[1],
                "fpr": cl["fpr"],
                "fpr_wilson95_low": fci[0],
                "fpr_wilson95_high": fci[1],
                "precision": cl["precision"],
                "specificity": cl["specificity"],
                "tp": cl["tp"],
                "fp": cl["fp"],
                "fn": cl["fn"],
                "tn": cl["tn"],
            }
        )

    comparison = pd.DataFrame(
        [
            {
                "comparison": "posterior_predictive vs energy",
                "pearson_score_correlation": float(
                    np.corrcoef(
                        scores["energy"],
                        scores["posterior_predictive"],
                    )[0, 1]
                ),
                "spearman_score_correlation": spearman_corr(
                    scores["energy"],
                    scores["posterior_predictive"],
                ),
                "max_abs_plugin_minus_energy_scaled": float(
                    np.max(
                        np.abs(
                            scores["plugin"] - scores["energy"]
                        )
                    )
                ),
                "fraction_patients_pp_score_above_energy_score": float(
                    np.mean(
                        scores["posterior_predictive"]
                        > scores["energy"]
                    )
                ),
            }
        ]
    )

    return pd.DataFrame(rows), delta_table, comparison


def alpha_sensitivity(
    oof: pd.DataFrame,
    alpha_grid: Sequence[float],
) -> pd.DataFrame:
    y = oof["ood_label"].to_numpy(int)
    pmap = {
        "energy": oof["energy_conformal_pvalue"].to_numpy(float),
        "posterior_predictive": oof[
            "posterior_predictive_conformal_pvalue"
        ].to_numpy(float),
    }
    rows = []
    for score_name, pv in pmap.items():
        for alpha in alpha_grid:
            rows.append(
                {
                    "score": score_name,
                    "alpha": float(alpha),
                    **classify(y, pv, float(alpha)),
                }
            )
    return pd.DataFrame(rows)


def mc_stability_summary(
    mc_patient: pd.DataFrame,
    oof: pd.DataFrame,
) -> pd.DataFrame:
    if mc_patient.empty:
        return pd.DataFrame()

    y_lookup = oof.set_index("cohort_index")["ood_label"].to_dict()
    full_count = int(mc_patient["posterior_draw_count"].max())

    full = (
        mc_patient[
            mc_patient["posterior_draw_count"] == full_count
        ]
        .set_index("cohort_index")["posterior_predictive_scaled"]
        .to_dict()
    )

    rows = []
    for M, g in mc_patient.groupby("posterior_draw_count"):
        g = g.sort_values("cohort_index")
        idx = g["cohort_index"].to_numpy(int)
        score = g["posterior_predictive_scaled"].to_numpy(float)
        y = np.array([int(y_lookup[i]) for i in idx], dtype=int)
        full_score = np.array([float(full[i]) for i in idx], dtype=float)
        diff = score - full_score

        rows.append(
            {
                "posterior_draw_count": int(M),
                "auroc": auc(y, score),
                "auprc": ap(y, score),
                "pearson_with_all_draw_score": float(
                    np.corrcoef(score, full_score)[0, 1]
                ),
                "spearman_with_all_draw_score": spearman_corr(
                    score, full_score
                ),
                "median_abs_scaled_score_difference": float(
                    np.median(np.abs(diff))
                ),
                "max_abs_scaled_score_difference": float(
                    np.max(np.abs(diff))
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("posterior_draw_count")


# =============================================================================
# Main
# =============================================================================

def run(args: argparse.Namespace) -> None:
    e_root = (
        REPO_ROOT
        / (
            args.e_results_dir
            or f"results/experiment_E/scalar_outer_crossfit_{args.profile}_pp_ready"
        )
    ).resolve()
    out = (
        REPO_ROOT
        / (
            args.output_dir
            or f"results/experiment_E/posterior_predictive_{args.profile}"
        )
    ).resolve()
    out.mkdir(parents=True, exist_ok=True)

    print("EXPERIMENT E-P -- FULL GRAPH-POSTERIOR PREDICTIVE SCORING")
    print("repo       :", REPO_ROOT)
    print("E input    :", e_root)
    print("output     :", out)
    print("build      :", BUILD)

    required_root = [
        e_root / "outer_oof_predictions.csv",
        e_root / "outer_main_paper_metrics.csv",
        e_root / "outer_fold_manifest.csv",
    ]
    missing_root = [str(p) for p in required_root if not p.exists()]
    if missing_root:
        raise FileNotFoundError(
            "PP-ready Experiment E root is incomplete:\n  "
            + "\n  ".join(missing_root)
        )

    old_oof = pd.read_csv(e_root / "outer_oof_predictions.csv")
    if len(old_oof) != 780:
        raise RuntimeError(
            f"Expected 780 completed Experiment E OOF rows, got {len(old_oof)}."
        )

    expr = data.ensure_expression_file(
        REPO_ROOT,
        args.expression_path,
        not args.no_ssl_verify,
    )
    panel = data.load_primary_panel(expr)
    if not hasattr(panel, "raw_expression"):
        raise AttributeError(
            "panel.raw_expression is required to reconstruct fold-specific "
            "normalization."
        )

    fold_predictions = []
    fold_metric_tables = []
    mc_tables = []
    fold_summaries = []

    for fold_no in range(1, args.n_folds + 1):
        e_fold = e_root / f"fold_{fold_no:02d}"
        pp_fold = out / f"fold_{fold_no:02d}"
        (
            pred,
            fmetrics,
            mcrows,
            fsummary,
        ) = fold_score_bundle(
            fold_no=fold_no,
            fold_dir=e_fold,
            panel=panel,
            old_oof=old_oof,
            alpha=args.alpha,
            mc_grid=() if args.skip_mc_stability else args.mc_grid,
            patient_batch_size=args.patient_batch_size,
            logdet_batch_size=args.logdet_batch_size,
            fold_output_dir=pp_fold,
        )
        fold_predictions.append(pred)
        fold_metric_tables.append(fmetrics)
        if not mcrows.empty:
            mc_tables.append(mcrows)
        fold_summaries.append(fsummary)

    oof = (
        pd.concat(fold_predictions, ignore_index=True)
        .sort_values("cohort_index")
        .reset_index(drop=True)
    )
    if len(oof) != 780 or oof["cohort_index"].duplicated().any():
        raise RuntimeError(
            "Posterior-predictive OOF predictions do not contain exactly "
            "one row for each of the 780 ER-labeled patients."
        )
    oof.to_csv(
        out / "posterior_predictive_oof_predictions.csv",
        index=False,
    )

    fold_metrics = pd.concat(
        fold_metric_tables,
        ignore_index=True,
    )
    fold_metrics.to_csv(
        out / "posterior_predictive_fold_metrics.csv",
        index=False,
    )

    main, delta, comparison = aggregate_main(
        oof,
        alpha=args.alpha,
        bootstrap_reps=args.bootstrap_reps,
        bootstrap_seed=args.bootstrap_seed,
    )
    main.to_csv(
        out / "posterior_predictive_main_metrics.csv",
        index=False,
    )
    delta.to_csv(
        out / "posterior_predictive_paired_bootstrap.csv",
        index=False,
    )
    comparison.to_csv(
        out / "posterior_predictive_score_comparison.csv",
        index=False,
    )

    alphas = sorted(set(tuple(args.alpha_grid) + (float(args.alpha),)))
    alpha_df = alpha_sensitivity(oof, alphas)
    alpha_df.to_csv(
        out / "posterior_predictive_alpha_sensitivity.csv",
        index=False,
    )

    if mc_tables:
        mc_patient = pd.concat(mc_tables, ignore_index=True)
        mc_patient.to_csv(
            out / "posterior_predictive_mc_patient_scores.csv",
            index=False,
        )
        mc_summary = mc_stability_summary(mc_patient, oof)
        mc_summary.to_csv(
            out / "posterior_predictive_mc_stability.csv",
            index=False,
        )
    else:
        mc_summary = pd.DataFrame()

    # Main numerical audits and interpretation helpers.
    main_idx = main.set_index("score")
    energy = main_idx.loc["energy"]
    pp = main_idx.loc["posterior_predictive"]
    delta_row = delta.iloc[0]
    comp_row = comparison.iloc[0]

    summary = {
        "build": BUILD,
        "input_experiment_E_root": str(e_root),
        "output_root": str(out),
        "n_outer_folds": int(args.n_folds),
        "n_oof_patients": int(len(oof)),
        "reference_population": "ER-positive",
        "contrast_population": "ER-negative",
        "primary_alpha": float(args.alpha),
        "score_definitions": {
            "energy": "z^T Qbar_A z",
            "plugin": "-log N(z;0,Qbar_A^{-1})",
            "posterior_predictive": (
                "-log mean_m N(z;0,Q_A(W^(m))^{-1})"
            ),
        },
        "posterior_predictive_is_nonlinear_in_graph_posterior": True,
        "plugin_should_rank_identically_to_energy": True,
        "energy_auroc": float(energy["auroc"]),
        "energy_auprc": float(energy["auprc"]),
        "posterior_predictive_auroc": float(pp["auroc"]),
        "posterior_predictive_auprc": float(pp["auprc"]),
        "delta_auroc_pp_minus_energy": float(
            delta_row["delta_auroc"]
        ),
        "delta_auroc_ci95": [
            float(delta_row["delta_auroc_ci95_low"]),
            float(delta_row["delta_auroc_ci95_high"]),
        ],
        "delta_auprc_pp_minus_energy": float(
            delta_row["delta_auprc"]
        ),
        "delta_auprc_ci95": [
            float(delta_row["delta_auprc_ci95_low"]),
            float(delta_row["delta_auprc_ci95_high"]),
        ],
        "energy_pp_spearman": float(
            comp_row["spearman_score_correlation"]
        ),
        "max_abs_plugin_minus_energy_scaled": float(
            comp_row["max_abs_plugin_minus_energy_scaled"]
        ),
        "folds": fold_summaries,
        "mc_stability_rows": (
            mc_summary.to_dict(orient="records")
            if not mc_summary.empty
            else []
        ),
        "interpretation_guardrail": (
            "Add posterior-predictive scoring to the main paper only if it "
            "provides a meaningful, Monte-Carlo-stable improvement over the "
            "existing energy score. Otherwise retain the current Experiment E "
            "and report full posterior-predictive scoring as future work or an "
            "appendix ablation."
        ),
    }
    write_json(
        out / "posterior_predictive_summary.json",
        summary,
    )

    print("\nFINAL SCORE COMPARISON")
    print("----------------------")
    for _, r in main.iterrows():
        print(
            f"{r['score']:>22s}: "
            f"AUROC={r['auroc']:.3f} "
            f"[{r['auroc_ci95_low']:.3f},{r['auroc_ci95_high']:.3f}], "
            f"AUPRC={r['auprc']:.3f} "
            f"[{r['auprc_ci95_low']:.3f},{r['auprc_ci95_high']:.3f}], "
            f"TPR={r['tpr']:.3f}, FPR={r['fpr']:.3f}"
        )

    print(
        "\nPP - energy: "
        f"delta AUROC={delta_row['delta_auroc']:+.4f} "
        f"[{delta_row['delta_auroc_ci95_low']:+.4f},"
        f"{delta_row['delta_auroc_ci95_high']:+.4f}]"
    )
    print(
        "PP - energy: "
        f"delta AUPRC={delta_row['delta_auprc']:+.4f} "
        f"[{delta_row['delta_auprc_ci95_low']:+.4f},"
        f"{delta_row['delta_auprc_ci95_high']:+.4f}]"
    )
    print(
        f"Energy-vs-PP Spearman correlation: "
        f"{comp_row['spearman_score_correlation']:.4f}"
    )

    if not mc_summary.empty:
        print("\nMC STABILITY")
        print("------------")
        print(
            mc_summary[
                [
                    "posterior_draw_count",
                    "auroc",
                    "auprc",
                    "spearman_with_all_draw_score",
                    "max_abs_scaled_score_difference",
                ]
            ].to_string(index=False)
        )

    print("\noutputs:", out)


# =============================================================================
# CLI
# =============================================================================

def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Experiment E-P: integrate the TCGA patient score over the full "
            "saved graph posterior without rerunning MCMC."
        )
    )
    p.add_argument(
        "--profile",
        choices=("smoke", "pilot", "paper"),
        default="paper",
    )
    p.add_argument(
        "--e-results-dir",
        default=None,
        help=(
            "PP-ready Experiment E root. Default: "
            "results/experiment_E/scalar_outer_crossfit_<profile>_pp_ready"
        ),
    )
    p.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Output root. Default: "
            "results/experiment_E/posterior_predictive_<profile>"
        ),
    )
    p.add_argument("--expression-path", default=None)
    p.add_argument("--no-ssl-verify", action="store_true")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument(
        "--alpha-grid",
        type=parse_float_grid,
        default=DEFAULT_ALPHA_GRID,
    )
    p.add_argument(
        "--bootstrap-reps",
        type=int,
        default=2000,
    )
    p.add_argument(
        "--bootstrap-seed",
        type=int,
        default=20260903,
    )
    p.add_argument(
        "--mc-grid",
        type=parse_mc_grid,
        default=parse_mc_grid(DEFAULT_MC_GRID),
        help=(
            "Posterior draw counts for MC stability, comma-separated; "
            'use "all" for all retained draws.'
        ),
    )
    p.add_argument(
        "--skip-mc-stability",
        action="store_true",
        help="Skip the posterior-draw-count stability audit.",
    )
    p.add_argument(
        "--patient-batch-size",
        type=int,
        default=64,
        help="Patients processed at once in predictive mixture calculations.",
    )
    p.add_argument(
        "--logdet-batch-size",
        type=int,
        default=4096,
        help="Posterior draws processed at once for determinant calculations.",
    )
    return p


def validate(args: argparse.Namespace) -> None:
    if args.n_folds < 2:
        raise ValueError("--n-folds must be >=2")
    if not 0.0 < args.alpha < 1.0:
        raise ValueError("--alpha must lie in (0,1)")
    if args.bootstrap_reps < 100:
        raise ValueError("--bootstrap-reps must be >=100")
    if args.patient_batch_size < 1:
        raise ValueError("--patient-batch-size must be >=1")
    if args.logdet_batch_size < 1:
        raise ValueError("--logdet-batch-size must be >=1")


if __name__ == "__main__":
    A = parser().parse_args()
    validate(A)
    run(A)
