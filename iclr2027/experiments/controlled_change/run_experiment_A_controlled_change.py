#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_experiment_A_controlled_change.py
=====================================
Corrected Experiment A for posterior structural-change detection in
matrix-valued gene-module graphs.

This file REPLACES the previous Experiment A driver.

It imports the frozen corrected model/sampler from

    src/gene_module_conemala_core.py

and adds three methodological corrections motivated by the five-seed pilot:

1. NULL-CALIBRATED CHANGE EVIDENCE
   --------------------------------
   The previous rule

       P(D_e > 0.5 | data_a, data_b) >= 0.95

   was not calibrated at n=200.  Even when the data-generating truths were identical,
   two independently inferred continuous posteriors produced positive AIRM
   distances, so unchanged edges were frequently called changed.

   This version keeps D_e as the EFFECT-SIZE quantity,

       D_e = d_AI(W_e^a, W_e^b),

   but separates "effect magnitude" from "evidence of change".

   For every replicate and sample size, an independent no-change dataset
   C0_null_repeat is generated from the EXACT SAME data-generating graph as C0_baseline.
   This gives an edge-specific finite-sample null distance distribution

       D_{e,null} = d_AI(W_e^{C0}, W_e^{C0'}).

   For a candidate condition c, the primary change-evidence statistic is

       R_e(c) = P(D_e(C0,c) > D_{e,null} | posterior draws),

   estimated by independent Monte Carlo pairing.  Under no structural change,
   R_e is expected to be near 0.5; strong changed edges should push R_e toward 1.

   The primary default decision rule is

       R_e(c) >= 0.95.

   We ALSO report:
       * null q95 of D,
       * P(D_candidate > null q95),
       * P(D_candidate > fixed delta) for descriptive thresholds only.

   Fixed-delta probabilities are NOT used as the primary detection rule.

2. SAMPLE-SIZE x EFFECT-SIZE DETECTABILITY
   ----------------------------------------
   The default pilot/paper design evaluates

       n in {200, 500, 1000}

   and sparse/orientation perturbation magnitudes

       D* in {0.50, 0.75, 1.00, 1.50}.

   The code therefore estimates a detection boundary rather than choosing one
   convenient perturbation.  It asks:

       "How large must a matrix-valued structural change be, at a given
        sample size, before it is distinguishable from finite-sample
        posterior uncertainty?"

   Sample sizes are NESTED within a replicate: for each condition we simulate
   max(n_grid) observations once and use the first n observations for each
   smaller n.  This gives cleaner paired sample-size comparisons.

3. DIRECTIONAL MODE MATCHING
   --------------------------
   The previous code matched generalized eigenvectors only by sorted eigenvalue order.
   This is fragile when generalized eigenvalues are close.

   For synthetic evaluation, this version matches each posterior generalized
   eigenvector to the data-generating generalized eigenvector by the permutation that
   maximizes total sign-invariant A-metric directional alignment.

   Direction alignment is only interpreted for data-generating directions that are:
       * active: |eta_true| >= eta_active_threshold, and
       * identifiable: separated from all other true eta values by at least
         mode_gap_threshold.

   This avoids treating directions inside a repeated/near-repeated generalized
   eigenspace as individually identifiable.

Scientific design
-----------------
Every independent replicate seed creates a fresh baseline graph W*.

Built-in conditions:

    C0_baseline
        Baseline data-generating graph.

    C0_null_repeat
        EXACT same data-generating graph as baseline, independent observations.
        Used only to calibrate the finite-sample null distance scale.

    sparse_Dxxx
        A single Immune--Structural edge receives a one-direction geodesic
        deformation with exact target AIRM magnitude D*.

    orientation_Dxxx
        Epigenetic--Immune receives an isospectral orthogonal rotation with
        target AIRM magnitude D*.  Ordinary eigenvalues, trace, and determinant
        are preserved.  This tests structural changes invisible to trace.

    mixed_Dxxx
        Optional heterogeneous condition in which three edges receive different
        strengthening/weakening directions, each normalized to the same target
        AIRM magnitude.  By default one mixed condition at D*=1.0 is included.

Default independent replicate seeds:
    11, 22, 33, 44, 55

Default corrected prior:
    d = 3
    nu = d + 2 = 5
    Psi = (1/nu) I = 0.2 I
    E[W_e] = I

n=1000 warm-start correction
----------------------------
The original v2 pilot showed that h=0.0016 had acceptable production behavior
once chains reached the typical set, but several prior-centered chains failed
to reach it during a 1000-transition burn-in.  For n>=1000 this corrected
version therefore:

    * initializes each chain from the SAME condition's converged n=500
      chain-specific posterior mean,
    * adds only a small intrinsic AIRM jitter to keep starts distinct,
    * uses at least 2000 discarded warm-up transitions,
    * keeps h(n)=0.008*200/n unchanged initially.

Because the n=200/500 run signatures are unchanged, previous valid results can
be resumed without rerunning them.

Step-size scaling
-----------------
The validated n=200 synthetic step size is h_200=0.008.
For larger n, the default uses

    h(n) = h_200 * 200 / n,

so:
    n=200  -> h=0.008
    n=500  -> h=0.0032
    n=1000 -> h=0.0016

No adaptation occurs during retained sampling.

Recommended workflow
--------------------
1. Smoke orchestration test:

    python3 -u experiments/controlled_change/run_experiment_A_controlled_change.py \
        --profile smoke --seeds 11

2. Full five-seed pilot with sample-size/effect-size sweep:

    python3 -u experiments/controlled_change/run_experiment_A_controlled_change.py \
        --profile pilot --seeds 11 22 33 44 55

3. ONLY after inspecting the pilot, paper-length chains:

    python3 -u experiments/controlled_change/run_experiment_A_controlled_change.py \
        --profile paper --seeds 11 22 33 44 55

Useful overrides
----------------
Custom sample sizes and effects:

    --sample-sizes 200 400 800
    --effect-sizes 0.5 1.0 1.5

Run only sparse and orientation families:

    --families sparse orientation

Disable mixed condition:

    --no-mixed

Change null-calibrated decision cutoff:

    --separation-cutoff 0.975

Increase/decrease posterior comparison draws:

    --comparison-draws 6000

Outputs
-------
results/experiment_A/controlled_structural_change_v2/<profile>/
├── experiment_config.json
├── seed_11/
│   ├── truth_manifest.csv
│   ├── n_200/
│   │   ├── condition_C0_baseline/
│   │   ├── condition_C0_null_repeat/
│   │   ├── condition_sparse_D0p50/
│   │   ├── ...
│   │   └── comparisons/
│   ├── n_500/
│   └── n_1000/
├── ...
├── condition_diagnostics.csv
├── null_distance_results.csv
├── edge_change_results.csv
├── directional_results.csv
├── detection_boundary_summary.csv
├── null_distance_summary.csv
├── directional_summary.csv
└── experiment_summary.json

Important interpretation
------------------------
* D_e remains a posterior effect-size distribution.
* R_e is a null-calibrated separation score, not a literal posterior
  probability that two continuous parameters are exactly unequal.
* Equal-tail coverage for D*=0 is NOT reported as a calibration measure:
  a continuous positive distance posterior generally has a positive lower
  quantile even when two separately fitted truths are exactly equal.
* Fixed P(D>delta) values are descriptive only in this corrected version.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# =============================================================================
# Import frozen core
# =============================================================================

THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[2]
SRC_DIR = REPO_ROOT / "src"

if not SRC_DIR.exists():
    raise FileNotFoundError(
        f"Expected repository source directory at {SRC_DIR}.\n"
        "Place this script in experiments/controlled_change/."
    )

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    import gene_module_conemala_core as core
except Exception as exc:
    raise RuntimeError(
        "Could not import src/gene_module_conemala_core.py."
    ) from exc


Array = np.ndarray

EDGE_LABELS = tuple(
    f"{core.MODULE_NAMES[i]}--{core.MODULE_NAMES[j]}"
    for i, j in core.MODULE_EDGES
)
EDGE_LABEL_TO_INDEX = {label: i for i, label in enumerate(EDGE_LABELS)}

DEFAULT_SEEDS = (11, 22, 33, 44, 55)
DEFAULT_NU = core.D + 2.0
DEFAULT_PSI_SCALE = 1.0 / DEFAULT_NU
DEFAULT_RHO = 0.5
DEFAULT_H_AT_200 = 8.0e-3

DEFAULT_FIXED_DELTAS = (0.25, 0.50, 0.75, 1.00, 1.50)


# =============================================================================
# Configuration
# =============================================================================

@dataclass(frozen=True)
class ExperimentConfig:
    profile: str
    output_dir: str

    sample_sizes: Tuple[int, ...]
    effect_sizes: Tuple[float, ...]
    families: Tuple[str, ...]
    include_mixed: bool
    mixed_effect_size: float

    rho: float
    nu: float
    psi_scale: float
    truth_scale: float

    n_chains: int
    burn_in: int
    retained: int
    thin: int
    h_at_200: float

    credible_level: float
    comparison_draws: int
    direction_draws: int

    separation_cutoff: float
    null_quantile: float
    eta_active_threshold: float
    mode_gap_threshold: float
    fixed_deltas: Tuple[float, ...]

    rhat_threshold: float
    min_ess_threshold: float
    save_samples: bool

    @property
    def psi(self) -> Array:
        return self.psi_scale * np.eye(core.D)

    def step_size(self, n_obs: int) -> float:
        return self.h_at_200 * 200.0 / float(n_obs)

    def validate(self) -> None:
        if self.profile not in {"smoke", "pilot", "paper"}:
            raise ValueError("profile must be smoke, pilot, or paper")
        if len(self.sample_sizes) == 0 or any(n < 2 for n in self.sample_sizes):
            raise ValueError("sample_sizes must contain integers >=2")
        if tuple(sorted(set(self.sample_sizes))) != self.sample_sizes:
            raise ValueError("sample_sizes must be unique and sorted")
        if len(self.effect_sizes) == 0 or any(x <= 0 for x in self.effect_sizes):
            raise ValueError("effect_sizes must be positive")
        valid_families = {"sparse", "orientation"}
        if any(f not in valid_families for f in self.families):
            raise ValueError(f"families must be chosen from {sorted(valid_families)}")
        if self.include_mixed and self.mixed_effect_size <= 0:
            raise ValueError("mixed_effect_size must be positive")
        if self.rho <= 0 or self.nu <= core.D - 1 or self.psi_scale <= 0:
            raise ValueError("invalid posterior hyperparameters")
        if self.truth_scale <= 0 or self.h_at_200 <= 0:
            raise ValueError("truth_scale and h_at_200 must be positive")
        if self.n_chains < 2:
            raise ValueError("use at least two chains")
        if self.burn_in < 0 or self.retained < 2 or self.thin < 1:
            raise ValueError("invalid MCMC lengths")
        if not 0 < self.credible_level < 1:
            raise ValueError("credible_level must lie in (0,1)")
        if self.comparison_draws < 100 or self.direction_draws < 50:
            raise ValueError("too few comparison/direction draws")
        if not 0.5 < self.separation_cutoff < 1.0:
            raise ValueError("separation_cutoff must lie in (0.5,1)")
        if not 0.5 < self.null_quantile < 1.0:
            raise ValueError("null_quantile must lie in (0.5,1)")
        if self.eta_active_threshold < 0 or self.mode_gap_threshold < 0:
            raise ValueError("direction thresholds must be nonnegative")
        if any(x < 0 for x in self.fixed_deltas):
            raise ValueError("fixed_deltas must be nonnegative")


def make_config(profile: str) -> ExperimentConfig:
    if profile == "smoke":
        cfg = ExperimentConfig(
            profile="smoke",
            output_dir="results/experiment_A/controlled_structural_change_v2/smoke",
            sample_sizes=(120,),
            effect_sizes=(0.75,),
            families=("sparse", "orientation"),
            include_mixed=True,
            mixed_effect_size=0.75,
            rho=DEFAULT_RHO,
            nu=DEFAULT_NU,
            psi_scale=DEFAULT_PSI_SCALE,
            truth_scale=1.0,
            n_chains=2,
            burn_in=40,
            retained=80,
            thin=2,
            h_at_200=DEFAULT_H_AT_200,
            credible_level=0.90,
            comparison_draws=400,
            direction_draws=200,
            separation_cutoff=0.95,
            null_quantile=0.95,
            eta_active_threshold=0.10,
            mode_gap_threshold=0.10,
            fixed_deltas=DEFAULT_FIXED_DELTAS,
            rhat_threshold=1.05,
            min_ess_threshold=20.0,
            save_samples=True,
        )
    elif profile == "pilot":
        cfg = ExperimentConfig(
            profile="pilot",
            output_dir="results/experiment_A/controlled_structural_change_v2/pilot",
            sample_sizes=(200, 500, 1000),
            effect_sizes=(0.50, 0.75, 1.00, 1.50),
            families=("sparse", "orientation"),
            include_mixed=True,
            mixed_effect_size=1.00,
            rho=DEFAULT_RHO,
            nu=DEFAULT_NU,
            psi_scale=DEFAULT_PSI_SCALE,
            truth_scale=1.0,
            n_chains=4,
            burn_in=1000,
            retained=2000,
            thin=5,
            h_at_200=DEFAULT_H_AT_200,
            credible_level=0.90,
            comparison_draws=4000,
            direction_draws=2000,
            separation_cutoff=0.95,
            null_quantile=0.95,
            eta_active_threshold=0.10,
            mode_gap_threshold=0.10,
            fixed_deltas=DEFAULT_FIXED_DELTAS,
            rhat_threshold=1.05,
            min_ess_threshold=400.0,
            save_samples=True,
        )
    elif profile == "paper":
        cfg = ExperimentConfig(
            profile="paper",
            output_dir="results/experiment_A/controlled_structural_change_v2/paper",
            sample_sizes=(200, 500, 1000),
            effect_sizes=(0.50, 0.75, 1.00, 1.50),
            families=("sparse", "orientation"),
            include_mixed=True,
            mixed_effect_size=1.00,
            rho=DEFAULT_RHO,
            nu=DEFAULT_NU,
            psi_scale=DEFAULT_PSI_SCALE,
            truth_scale=1.0,
            n_chains=4,
            burn_in=4000,
            retained=12000,
            thin=10,
            h_at_200=DEFAULT_H_AT_200,
            credible_level=0.90,
            comparison_draws=8000,
            direction_draws=4000,
            separation_cutoff=0.95,
            null_quantile=0.95,
            eta_active_threshold=0.10,
            mode_gap_threshold=0.10,
            fixed_deltas=DEFAULT_FIXED_DELTAS,
            rhat_threshold=1.05,
            min_ess_threshold=400.0,
            save_samples=True,
        )
    else:
        raise ValueError("profile must be smoke, pilot, or paper")
    cfg.validate()
    return cfg


# =============================================================================
# Generic helpers
# =============================================================================

def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def derived_seed(*values: int) -> int:
    seq = np.random.SeedSequence([int(v) for v in values])
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def safe_float_tag(x: float) -> str:
    text = f"{float(x):.2f}"
    return text.replace("-", "m").replace(".", "p")


def finite_mean(x: Iterable[float]) -> float:
    a = np.asarray(list(x), dtype=float)
    a = a[np.isfinite(a)]
    return float(np.mean(a)) if a.size else float("nan")


def finite_sd(x: Iterable[float]) -> float:
    a = np.asarray(list(x), dtype=float)
    a = a[np.isfinite(a)]
    return float(np.std(a, ddof=1)) if a.size > 1 else float("nan")


def quantile_interval(x: Array, level: float) -> Tuple[float, float]:
    alpha = 0.5 * (1.0 - level)
    lo, hi = np.quantile(np.asarray(x, dtype=float), [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def scenario_hash(cfg: ExperimentConfig) -> str:
    payload = {
        "sample_sizes": cfg.sample_sizes,
        "effect_sizes": cfg.effect_sizes,
        "families": cfg.families,
        "include_mixed": cfg.include_mixed,
        "mixed_effect_size": cfg.mixed_effect_size,
        "rho": cfg.rho,
        "nu": cfg.nu,
        "psi_scale": cfg.psi_scale,
        "truth_scale": cfg.truth_scale,
    }
    text = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# =============================================================================
# Matrix deformation geometry
# =============================================================================

def generalized_deformation(a: Array, b: Array) -> Tuple[Array, Array, float]:
    """
    Solve B v = lambda A v.

    Returns eta=log(lambda) sorted ascending, generalized eigenvectors as
    columns, and D=sqrt(sum eta^2)=d_AI(A,B).
    """
    _, a_inv_root = core.spd_sqrt_and_inv_sqrt(a)
    rel = core.sym(a_inv_root @ b @ a_inv_root)
    lam, u = np.linalg.eigh(rel)
    if np.min(lam) <= 0:
        raise np.linalg.LinAlgError("relative matrix is not SPD")

    eta = np.log(lam)
    v = a_inv_root @ u

    for k in range(core.D):
        norm_a = math.sqrt(max(float(v[:, k].T @ a @ v[:, k]), 1e-15))
        v[:, k] /= norm_a

    d_spec = float(np.linalg.norm(eta))
    d_direct = core.airm_distance(a, b)
    if not math.isclose(d_spec, d_direct, rel_tol=1e-8, abs_tol=1e-10):
        raise RuntimeError(
            f"AIRM identity failed: spectral={d_spec:.12g}, direct={d_direct:.12g}"
        )
    return eta, v, d_spec


def metric_alignment(v1: Array, v2: Array, metric: Array) -> float:
    """Sign-invariant cosine under x^T metric y."""
    metric = core.sym(metric)
    a = np.asarray(v1, dtype=float)
    b = np.asarray(v2, dtype=float)
    na = math.sqrt(max(float(a.T @ metric @ a), 1e-15))
    nb = math.sqrt(max(float(b.T @ metric @ b), 1e-15))
    value = abs(float((a / na).T @ metric @ (b / nb)))
    return float(np.clip(value, 0.0, 1.0))


def match_modes_to_truth(
    eta_true: Array,
    v_true: Array,
    eta_est: Array,
    v_est: Array,
    metric_true: Array,
) -> Tuple[Array, Array, Array, Tuple[int, ...]]:
    """
    Reorder estimated generalized eigenvectors using maximum total directional alignment.

    d=3, so brute-force 3! assignment is exact and trivial.
    """
    alignment = np.empty((core.D, core.D), dtype=float)
    for i in range(core.D):
        for j in range(core.D):
            alignment[i, j] = metric_alignment(
                v_true[:, i], v_est[:, j], metric_true
            )

    best_perm: Optional[Tuple[int, ...]] = None
    best_score = -np.inf
    for perm in itertools.permutations(range(core.D)):
        score = sum(alignment[i, perm[i]] for i in range(core.D))
        if score > best_score:
            best_score = score
            best_perm = tuple(perm)

    assert best_perm is not None
    eta_matched = eta_est[list(best_perm)]
    v_matched = v_est[:, list(best_perm)]
    align_matched = np.asarray(
        [alignment[i, best_perm[i]] for i in range(core.D)],
        dtype=float,
    )
    return eta_matched, v_matched, align_matched, best_perm


def true_mode_identifiability(
    eta_true: Array,
    active_threshold: float,
    gap_threshold: float,
) -> Tuple[Array, Array]:
    active = np.abs(eta_true) >= active_threshold
    identifiable = np.ones(core.D, dtype=bool)

    for k in range(core.D):
        other = [j for j in range(core.D) if j != k]
        min_gap = min(abs(float(eta_true[k] - eta_true[j])) for j in other)
        identifiable[k] = min_gap >= gap_threshold

    return active, identifiable


# =============================================================================
# Controlled perturbations
# =============================================================================

def geodesic_eta_perturbation(
    a: Array,
    eta: Sequence[float],
    basis: Optional[Array] = None,
) -> Array:
    eta = np.asarray(eta, dtype=float)
    if eta.shape != (core.D,):
        raise ValueError(f"eta must have shape {(core.D,)}")
    u = np.eye(core.D) if basis is None else np.asarray(basis, dtype=float)
    q, _ = np.linalg.qr(u)
    h = core.sym(q @ np.diag(eta) @ q.T)
    root, _ = core.spd_sqrt_and_inv_sqrt(a)
    b = core.sym(root @ core.sym_expm(h) @ root)
    np.linalg.cholesky(b)
    return b


def sparse_direction_condition(baseline: Array, effect: float) -> Array:
    """
    One exact AIRM change on Immune--Structural.

    eta=(0,0,effect), so D*=effect exactly.
    """
    w = baseline.copy()
    e = EDGE_LABELS.index("Immune--Structural")
    w[e] = geodesic_eta_perturbation(w[e], [0.0, 0.0, float(effect)])
    return w


def rotation_matrix_in_eigenbasis(
    eigvecs: Array,
    plane: Tuple[int, int],
    theta: float,
) -> Array:
    i, j = plane
    local = np.eye(core.D)
    c, s = math.cos(theta), math.sin(theta)
    local[i, i] = c
    local[j, j] = c
    local[i, j] = -s
    local[j, i] = s
    return eigvecs @ local @ eigvecs.T


def orientation_condition(
    baseline: Array,
    effect: float,
    plane: Tuple[int, int] = (0, 2),
) -> Tuple[Array, Dict[str, float]]:
    """
    Isospectral rotation of Epigenetic--Immune targeting d_AI=effect.

    Trace, determinant and ordinary eigenvalues are preserved up to numerical
    precision.  A dense deterministic angle search is sufficient for d=3.
    """
    w = baseline.copy()
    e = EDGE_LABELS.index("Epigenetic--Immune")
    a = core.sym(w[e])
    _, eigvecs = np.linalg.eigh(a)

    def rotated(theta: float) -> Array:
        r = rotation_matrix_in_eigenbasis(eigvecs, plane, theta)
        return core.sym(r @ a @ r.T)

    grid = np.linspace(0.0, math.pi / 2.0, 1441)
    distances = np.asarray(
        [core.airm_distance(a, rotated(theta)) for theta in grid],
        dtype=float,
    )
    k = int(np.argmin(np.abs(distances - float(effect))))
    theta = float(grid[k])
    b = rotated(theta)
    w[e] = b

    eig_a = np.linalg.eigvalsh(a)
    eig_b = np.linalg.eigvalsh(b)

    return w, {
        "target_effect": float(effect),
        "realized_effect": float(distances[k]),
        "angle_deg": float(math.degrees(theta)),
        "trace_change": float(np.trace(b) - np.trace(a)),
        "logdet_change": float(core.spd_logdet(b) - core.spd_logdet(a)),
        "max_abs_ordinary_eigenvalue_change": float(
            np.max(np.abs(eig_a - eig_b))
        ),
        "max_achievable_effect_in_plane": float(np.max(distances)),
    }


def normalized_eta(base: Sequence[float], target_norm: float) -> Array:
    x = np.asarray(base, dtype=float)
    norm = np.linalg.norm(x)
    if norm <= 0:
        raise ValueError("base eta vector cannot be zero")
    return x * (float(target_norm) / norm)


def mixed_condition(baseline: Array, effect: float) -> Array:
    """
    Three heterogeneous changed edges, each with D*=effect exactly.

    The signs differ across directions and edges.
    """
    w = baseline.copy()
    specs = {
        "Immune--Structural": [0.00, 0.35, 0.65],
        "Metabolic--Structural": [-1.00, 0.00, 0.00],
        "Structural--Signalling": [-0.60, 0.20, 0.77],
    }
    for label, base_eta in specs.items():
        e = EDGE_LABELS.index(label)
        eta = normalized_eta(base_eta, effect)
        w[e] = geodesic_eta_perturbation(w[e], eta)
    return w


@dataclass
class ConditionTruth:
    name: str
    family: str
    target_effect: float
    weights: Array
    metadata: Dict[str, Any]


def build_conditions(
    baseline: Array,
    cfg: ExperimentConfig,
) -> List[ConditionTruth]:
    conditions: List[ConditionTruth] = [
        ConditionTruth(
            name="C0_baseline",
            family="baseline",
            target_effect=0.0,
            weights=baseline.copy(),
            metadata={},
        ),
        ConditionTruth(
            name="C0_null_repeat",
            family="null",
            target_effect=0.0,
            weights=baseline.copy(),
            metadata={},
        ),
    ]

    for effect in cfg.effect_sizes:
        tag = safe_float_tag(effect)

        if "sparse" in cfg.families:
            w = sparse_direction_condition(baseline, effect)
            conditions.append(
                ConditionTruth(
                    name=f"sparse_D{tag}",
                    family="sparse",
                    target_effect=float(effect),
                    weights=w,
                    metadata={
                        "changed_edge": "Immune--Structural",
                        "construction": "single geodesic generalized direction",
                    },
                )
            )

        if "orientation" in cfg.families:
            w, meta = orientation_condition(baseline, effect)
            conditions.append(
                ConditionTruth(
                    name=f"orientation_D{tag}",
                    family="orientation",
                    target_effect=float(effect),
                    weights=w,
                    metadata={
                        "changed_edge": "Epigenetic--Immune",
                        "construction": "isospectral orthogonal rotation",
                        **meta,
                    },
                )
            )

    if cfg.include_mixed:
        effect = float(cfg.mixed_effect_size)
        tag = safe_float_tag(effect)
        conditions.append(
            ConditionTruth(
                name=f"mixed_D{tag}",
                family="mixed",
                target_effect=effect,
                weights=mixed_condition(baseline, effect),
                metadata={
                    "changed_edges": [
                        "Immune--Structural",
                        "Metabolic--Structural",
                        "Structural--Signalling",
                    ],
                    "construction": (
                        "three heterogeneous geodesic deformations with "
                        "equal AIRM norm and mixed signs"
                    ),
                },
            )
        )

    return conditions


# =============================================================================
# Truth summaries
# =============================================================================

def truth_manifest(
    baseline: Array,
    conditions: Sequence[ConditionTruth],
    dataset_seed: int,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for condition in conditions:
        for e, label in enumerate(EDGE_LABELS):
            eta, _, d = generalized_deformation(
                baseline[e], condition.weights[e]
            )
            eig = np.linalg.eigvalsh(core.sym(condition.weights[e]))
            rows.append({
                "dataset_seed": int(dataset_seed),
                "condition": condition.name,
                "family": condition.family,
                "target_effect": condition.target_effect,
                "edge_index": e,
                "edge": label,
                "D_true_from_baseline": float(d),
                "planted_changed": bool(d > 1e-10),
                "eta_true_1": float(eta[0]),
                "eta_true_2": float(eta[1]),
                "eta_true_3": float(eta[2]),
                "trace_true": float(np.trace(condition.weights[e])),
                "logdet_true": float(core.spd_logdet(condition.weights[e])),
                "ordinary_eig_1": float(eig[0]),
                "ordinary_eig_2": float(eig[1]),
                "ordinary_eig_3": float(eig[2]),
            })
    return pd.DataFrame(rows)


# =============================================================================
# Nested data generation
# =============================================================================

@dataclass
class ConditionData:
    y_max: Array
    q_true: Array


def simulate_nested_condition_data(
    conditions: Sequence[ConditionTruth],
    max_n: int,
    rho: float,
    dataset_seed: int,
) -> Dict[str, ConditionData]:
    out: Dict[str, ConditionData] = {}

    for condition_index, condition in enumerate(conditions):
        data_seed = derived_seed(dataset_seed, condition_index, 91009)
        rng = np.random.default_rng(data_seed)
        y, _, q_true = core.simulate_zero_mean_gaussian(
            condition.weights,
            n=max_n,
            rho=rho,
            rng=rng,
        )
        out[condition.name] = ConditionData(
            y_max=y,
            q_true=q_true,
        )

    return out


# =============================================================================
# Large-n initialization / warm-up correction
# =============================================================================

def effective_burn_in(cfg: ExperimentConfig, n_obs: int) -> int:
    """
    Use a longer discarded warm-up at n>=1000.

    The previous pilot showed that h=0.0016 had reasonable production
    acceptance once chains reached the typical set, but some prior-centered
    chains did not reach it within 1000 burn-in transitions.  We therefore
    retain the validated step-size scaling and increase only discarded warm-up.
    """
    if n_obs >= 1000:
        return max(int(cfg.burn_in), 2000)
    return int(cfg.burn_in)


def _airm_jitter_weights(
    center: Array,
    chain_index: int,
    rng: np.random.Generator,
) -> Array:
    """
    Apply a small intrinsic SPD perturbation around a warm-start center.

    The n=500 chain-specific posterior means are already distinct.  The small
    AIRM jitter below avoids identical/near-identical starts while keeping every
    chain close to the n=1000 typical set.
    """
    center = np.asarray(center, dtype=float)
    out = np.empty_like(center)

    # Mild per-edge radius; deliberately much smaller than the old prior-scale
    # overdispersion that caused the n=1000 burn-in failures.
    radius = 0.02 + 0.01 * int(chain_index)

    for e in range(core.E):
        root, _ = core.spd_sqrt_and_inv_sqrt(center[e])

        z = rng.normal(size=(core.D, core.D))
        z = core.sym(z)
        z_norm = float(np.linalg.norm(z, ord="fro"))
        if z_norm < 1e-12:
            z = np.eye(core.D)
            z_norm = float(np.linalg.norm(z, ord="fro"))
        z = z / z_norm

        out[e] = core.sym(root @ core.sym_expm(radius * z) @ root)
        np.linalg.cholesky(out[e])

    return out


def load_n500_warm_start_centers(
    current_condition_out: Path,
    n_chains: int,
) -> Optional[Array]:
    """
    Load chain-specific n=500 posterior means for the SAME seed/condition.

    Expected current path:
        seed_xx/n_1000/condition_NAME/

    Warm-start source:
        seed_xx/n_500/condition_NAME/posterior_samples.npz

    Returns shape (n_chains,E,d,d), or None if unavailable/incompatible.
    """
    seed_dir = current_condition_out.parent.parent
    warm_path = (
        seed_dir
        / "n_500"
        / current_condition_out.name
        / "posterior_samples.npz"
    )

    if not warm_path.exists():
        return None

    try:
        arr = np.asarray(
            np.load(warm_path)["samples_by_chain"],
            dtype=float,
        )
    except Exception:
        return None

    if (
        arr.ndim != 5
        or arr.shape[0] < n_chains
        or arr.shape[2:] != (core.E, core.D, core.D)
    ):
        return None

    centers = np.empty((n_chains, core.E, core.D, core.D), dtype=float)
    for c in range(n_chains):
        # Euclidean mean of SPD matrices is SPD because the SPD cone is convex.
        centers[c] = np.mean(arr[c], axis=0)
        for e in range(core.E):
            centers[c, e] = core.sym(centers[c, e])
            np.linalg.cholesky(centers[c, e])

    return centers


# =============================================================================
# Single-condition posterior fit
# =============================================================================

def run_signature(
    cfg: ExperimentConfig,
    dataset_seed: int,
    n_obs: int,
    condition: ConditionTruth,
    chain_seed_base: int,
) -> Dict[str, Any]:
    # IMPORTANT: preserve the exact old signature for n<1000 so existing
    # n=200 and n=500 pilot fits remain resumable without rerunning them.
    signature = {
        "version": "experiment_A_v2_null_calibrated",
        "profile": cfg.profile,
        "dataset_seed": int(dataset_seed),
        "n_obs": int(n_obs),
        "condition": condition.name,
        "family": condition.family,
        "target_effect": float(condition.target_effect),
        "rho": cfg.rho,
        "nu": cfg.nu,
        "psi_scale": cfg.psi_scale,
        "truth_scale": cfg.truth_scale,
        "n_chains": cfg.n_chains,
        "burn_in": (
            effective_burn_in(cfg, n_obs)
            if n_obs >= 1000
            else cfg.burn_in
        ),
        "retained": cfg.retained,
        "thin": cfg.thin,
        "step_size": cfg.step_size(n_obs),
        "chain_seed_base": int(chain_seed_base),
    }

    if n_obs >= 1000:
        signature["initialization_strategy"] = (
            "same-seed same-condition n500 chain posterior mean "
            "+ mild AIRM jitter"
        )

    return signature


def compatible_saved_fit(
    out: Path,
    signature: Mapping[str, Any],
) -> bool:
    required = [
        out / "run_signature.json",
        out / "condition_summary.json",
        out / "sampler_diagnostics.csv",
        out / "posterior_samples.npz",
    ]
    if not all(p.exists() for p in required):
        return False
    try:
        old = read_json(out / "run_signature.json")
    except Exception:
        return False
    return old == dict(signature)


def load_saved_fit(out: Path) -> Dict[str, Any]:
    npz = np.load(out / "posterior_samples.npz")
    samples_by_chain = np.asarray(npz["samples_by_chain"], dtype=float)
    return {
        "samples_by_chain": samples_by_chain,
        "pooled": samples_by_chain.reshape(-1, core.E, core.D, core.D),
        "summary": read_json(out / "condition_summary.json"),
        "diagnostics": pd.read_csv(out / "sampler_diagnostics.csv"),
    }


def fit_condition(
    cfg: ExperimentConfig,
    dataset_seed: int,
    replicate_index: int,
    n_obs: int,
    condition_index: int,
    condition: ConditionTruth,
    data: ConditionData,
    out: Path,
    force: bool,
) -> Dict[str, Any]:
    chain_seed_base = (
        500_000
        + replicate_index * 100_000
        + n_obs * 100
        + condition_index * 1_000
    )
    signature = run_signature(
        cfg, dataset_seed, n_obs, condition, chain_seed_base
    )

    if not force and compatible_saved_fit(out, signature):
        print(f"      [resume] {condition.name}")
        return load_saved_fit(out)

    out.mkdir(parents=True, exist_ok=True)
    y = np.asarray(data.y_max[:n_obs], dtype=float)

    posterior = core.GeneModulePosterior(
        y=y,
        edges=core.MODULE_EDGES,
        m=core.M,
        d=core.D,
        rho=cfg.rho,
        nu=cfg.nu,
        psi=cfg.psi,
    )

    grad_audit = core.directional_gradient_audit(
        posterior,
        condition.weights,
        seed=derived_seed(dataset_seed, n_obs, condition_index, 88001),
    )

    chain_results: List[core.ChainResult] = []
    h = cfg.step_size(n_obs)
    burn_eff = effective_burn_in(cfg, n_obs)

    # For n>=1000, initialize from the corresponding converged n=500
    # posterior.  The n grids are nested, so this is a natural warm start.
    # It affects only initialization; all warm-up is discarded and the exact
    # n=1000 target/MH kernel is unchanged.
    warm_centers: Optional[Array] = None
    if n_obs >= 1000:
        warm_centers = load_n500_warm_start_centers(
            current_condition_out=out,
            n_chains=cfg.n_chains,
        )
        if warm_centers is None:
            print(
                "        [warning] n=500 warm start unavailable; "
                "falling back to prior-centered dispersed initialization"
            )
        else:
            print(
                f"        [warm start] n=500 chain posterior means; "
                f"discarded burn-in={burn_eff}"
            )

    for c in range(cfg.n_chains):
        init_rng = np.random.default_rng(
            derived_seed(dataset_seed, n_obs, condition_index, c, 77123)
        )

        if warm_centers is not None:
            w_init = _airm_jitter_weights(
                warm_centers[c],
                chain_index=c,
                rng=init_rng,
            )
        else:
            w_init = core.dispersed_initial_weights(
                posterior, c, init_rng
            )

        result = core.run_conemala_chain(
            posterior=posterior,
            w_init=w_init,
            burn_in=burn_eff,
            retained=cfg.retained,
            thin=cfg.thin,
            step_size=h,
            seed=chain_seed_base + c,
        )
        chain_results.append(result)
        print(
            f"        chain {c+1}/{cfg.n_chains}: "
            f"burn_acc={result.burn_acceptance:.3f} "
            f"prod_acc={result.acceptance:.3f} "
            f"fail={result.numerical_failure_rate:.4f} "
            f"time={result.runtime_sec:.2f}s"
        )

    samples_by_chain = np.stack([r.samples for r in chain_results], axis=0)
    pooled = samples_by_chain.reshape(-1, core.E, core.D, core.D)

    diag_df = core.summarize_diagnostics(
        posterior, samples_by_chain, chain_results
    )

    max_rhat = float(diag_df["rank_split_rhat"].max())
    min_ess = float(diag_df["ess"].min())
    max_failure = float(
        max(r.numerical_failure_rate for r in chain_results)
    )
    pass_gate = bool(
        np.isfinite(max_rhat)
        and np.isfinite(min_ess)
        and max_rhat <= cfg.rhat_threshold
        and min_ess >= cfg.min_ess_threshold
        and max_failure == 0.0
    )

    q_eigs = np.linalg.eigvalsh(core.sym(data.q_true))
    summary = {
        "experiment": "Experiment A v2",
        "dataset_seed": int(dataset_seed),
        "n_obs": int(n_obs),
        "condition": condition.name,
        "family": condition.family,
        "target_effect": float(condition.target_effect),
        "prior": {
            "nu": cfg.nu,
            "psi_scale": cfg.psi_scale,
            "prior_mean_multiple_of_I": cfg.nu * cfg.psi_scale,
        },
        "sampler": {
            "step_size": h,
            "n_chains": cfg.n_chains,
            "burn_in": burn_eff,
            "retained": cfg.retained,
            "thin": cfg.thin,
            "production_acceptance_by_chain": [
                float(r.acceptance) for r in chain_results
            ],
            "burn_acceptance_by_chain": [
                float(r.burn_acceptance) for r in chain_results
            ],
            "numerical_failure_rate_by_chain": [
                float(r.numerical_failure_rate) for r in chain_results
            ],
        },
        "gradient_audit": grad_audit,
        "diagnostics": {
            "max_rank_split_rhat": max_rhat,
            "min_ess": min_ess,
            "max_numerical_failure_rate": max_failure,
            "gate_pass": pass_gate,
        },
        "truth_precision": {
            "lambda_min": float(q_eigs[0]),
            "condition_number": float(q_eigs[-1] / q_eigs[0]),
        },
    }

    write_json(out / "run_signature.json", signature)
    write_json(out / "condition_summary.json", summary)
    diag_df.to_csv(out / "sampler_diagnostics.csv", index=False)

    np.savez_compressed(
        out / "truth_and_data.npz",
        W_true=condition.weights,
        Y=y,
        Q_true=data.q_true,
    )

    if cfg.save_samples:
        np.savez_compressed(
            out / "posterior_samples.npz",
            samples_by_chain=samples_by_chain,
        )

    return {
        "samples_by_chain": samples_by_chain,
        "pooled": pooled,
        "summary": summary,
        "diagnostics": diag_df,
    }


# =============================================================================
# Posterior distance draws
# =============================================================================

def draw_product_distances(
    pooled_a: Array,
    pooled_b: Array,
    n_draws: int,
    rng: np.random.Generator,
) -> Tuple[Array, Array, Array]:
    """
    Independent product-posterior draws.

    Returns:
        distances shape (n_draws,E)
        index_a
        index_b
    """
    ia = rng.choice(
        len(pooled_a), size=n_draws, replace=(n_draws > len(pooled_a))
    )
    ib = rng.choice(
        len(pooled_b), size=n_draws, replace=(n_draws > len(pooled_b))
    )

    distances = np.empty((n_draws, core.E), dtype=float)
    for t in range(n_draws):
        for e in range(core.E):
            distances[t, e] = core.airm_distance(
                pooled_a[ia[t], e],
                pooled_b[ib[t], e],
            )
    return distances, ia, ib


# =============================================================================
# Null calibration
# =============================================================================

def null_distance_table(
    dataset_seed: int,
    n_obs: int,
    null_draws: Array,
    cfg: ExperimentConfig,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    rng = np.random.default_rng(
        derived_seed(dataset_seed, n_obs, 33091)
    )

    for e, edge in enumerate(EDGE_LABELS):
        d = np.asarray(null_draws[:, e], dtype=float)
        q_null = float(np.quantile(d, cfg.null_quantile))

        # Self-separation sanity check: two independent resamples from the same
        # null distribution should give ~0.5.
        a = rng.choice(d, size=len(d), replace=True)
        b = rng.choice(d, size=len(d), replace=True)
        self_sep = float(np.mean(a > b))

        row = {
            "dataset_seed": int(dataset_seed),
            "n_obs": int(n_obs),
            "edge_index": e,
            "edge": edge,
            "null_D_mean": float(np.mean(d)),
            "null_D_median": float(np.median(d)),
            "null_D_sd": float(np.std(d, ddof=1)),
            "null_quantile_level": cfg.null_quantile,
            "null_D_quantile": q_null,
            "null_self_separation_score": self_sep,
        }
        for delta in cfg.fixed_deltas:
            row[f"null_p_D_gt_{safe_float_tag(delta)}"] = float(
                np.mean(d > delta)
            )
        rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
# Candidate comparison and directional recovery
# =============================================================================

def compare_candidate_to_baseline(
    *,
    dataset_seed: int,
    n_obs: int,
    baseline_truth: Array,
    condition: ConditionTruth,
    pooled_baseline: Array,
    pooled_candidate: Array,
    candidate_distances: Array,
    null_distances: Array,
    cfg: ExperimentConfig,
    comparison_seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    rng = np.random.default_rng(comparison_seed)

    edge_rows: List[Dict[str, Any]] = []
    direction_rows: List[Dict[str, Any]] = []

    mean_baseline = np.mean(pooled_baseline, axis=0)
    mean_candidate = np.mean(pooled_candidate, axis=0)

    # Separate index draws for directional analysis.
    n_dir = min(cfg.direction_draws, len(pooled_baseline), len(pooled_candidate))
    ia_dir = rng.choice(
        len(pooled_baseline), size=n_dir, replace=False
    )
    ib_dir = rng.choice(
        len(pooled_candidate), size=n_dir, replace=False
    )

    for e, edge in enumerate(EDGE_LABELS):
        eta_true, v_true, d_true = generalized_deformation(
            baseline_truth[e], condition.weights[e]
        )
        planted_changed = bool(d_true > 1e-10)

        dc = np.asarray(candidate_distances[:, e], dtype=float)
        dn = np.asarray(null_distances[:, e], dtype=float)

        # Primary null-calibrated score:
        # P(D_candidate > D_null), estimated by fresh independent resampling.
        n_sep = min(len(dc), len(dn))
        dc_sep = rng.choice(dc, size=n_sep, replace=True)
        dn_sep = rng.choice(dn, size=n_sep, replace=True)
        separation_score = float(np.mean(dc_sep > dn_sep))

        null_q = float(np.quantile(dn, cfg.null_quantile))
        p_above_null_q = float(np.mean(dc > null_q))
        call = bool(separation_score >= cfg.separation_cutoff)

        d_lo, d_hi = quantile_interval(dc, cfg.credible_level)
        d_coverage_nonzero = (
            bool(d_lo <= d_true <= d_hi)
            if planted_changed
            else np.nan
        )

        trace_true = float(
            np.trace(condition.weights[e]) - np.trace(baseline_truth[e])
        )
        trace_draws = (
            np.trace(pooled_candidate[:, e], axis1=-2, axis2=-1)
        )
        trace_base_draws = (
            np.trace(pooled_baseline[:, e], axis1=-2, axis2=-1)
        )
        n_trace = min(len(trace_draws), len(trace_base_draws), cfg.comparison_draws)
        tr_a = rng.choice(trace_base_draws, size=n_trace, replace=True)
        tr_b = rng.choice(trace_draws, size=n_trace, replace=True)
        trace_delta_draws = tr_b - tr_a
        tr_lo, tr_hi = quantile_interval(
            trace_delta_draws, cfg.credible_level
        )

        row: Dict[str, Any] = {
            "dataset_seed": int(dataset_seed),
            "n_obs": int(n_obs),
            "condition": condition.name,
            "family": condition.family,
            "target_effect": float(condition.target_effect),
            "edge_index": e,
            "edge": edge,
            "planted_changed": planted_changed,
            "D_true": float(d_true),
            "D_post_mean": float(np.mean(dc)),
            "D_post_median": float(np.median(dc)),
            "D_ci_low": float(d_lo),
            "D_ci_high": float(d_hi),
            "D_coverage_nonzero_only": d_coverage_nonzero,
            "D_abs_error_post_mean": float(abs(np.mean(dc) - d_true)),
            "D_posterior_mean_matrix_distance": float(
                core.airm_distance(mean_baseline[e], mean_candidate[e])
            ),
            "null_D_mean": float(np.mean(dn)),
            "null_D_median": float(np.median(dn)),
            "null_D_q": null_q,
            "null_quantile_level": cfg.null_quantile,
            "null_calibrated_separation_score": separation_score,
            "p_D_candidate_gt_null_q": p_above_null_q,
            "separation_cutoff": cfg.separation_cutoff,
            "posterior_change_call": call,
            "TP": bool(planted_changed and call),
            "FP": bool((not planted_changed) and call),
            "FN": bool(planted_changed and (not call)),
            "TN": bool((not planted_changed) and (not call)),
            "distance_excess_mean_over_null": float(
                np.mean(dc) - np.mean(dn)
            ),
            "distance_ratio_median_to_null": float(
                np.median(dc) / max(np.median(dn), 1e-12)
            ),
            "trace_delta_true": trace_true,
            "trace_delta_post_mean": float(np.mean(trace_delta_draws)),
            "trace_delta_ci_low": float(tr_lo),
            "trace_delta_ci_high": float(tr_hi),
            "trace_delta_truth_covered": bool(
                tr_lo <= trace_true <= tr_hi
            ),
        }

        for delta in cfg.fixed_deltas:
            row[f"p_D_gt_{safe_float_tag(delta)}"] = float(
                np.mean(dc > delta)
            )

        edge_rows.append(row)

        # Directional recovery is meaningful only for changed edges.
        if not planted_changed:
            continue

        active, identifiable = true_mode_identifiability(
            eta_true,
            cfg.eta_active_threshold,
            cfg.mode_gap_threshold,
        )

        eta_draws = np.empty((n_dir, core.D), dtype=float)
        align_draws = np.empty((n_dir, core.D), dtype=float)

        for t in range(n_dir):
            a_draw = pooled_baseline[ia_dir[t], e]
            b_draw = pooled_candidate[ib_dir[t], e]
            eta_est, v_est, _ = generalized_deformation(
                a_draw, b_draw
            )
            eta_match, _, align_match, _ = match_modes_to_truth(
                eta_true=eta_true,
                v_true=v_true,
                eta_est=eta_est,
                v_est=v_est,
                metric_true=baseline_truth[e],
            )
            eta_draws[t] = eta_match
            align_draws[t] = align_match

        for k in range(core.D):
            x = eta_draws[:, k]
            lo, hi = quantile_interval(x, cfg.credible_level)

            if eta_true[k] > cfg.eta_active_threshold:
                sign_recovery = float(np.mean(x > 0))
            elif eta_true[k] < -cfg.eta_active_threshold:
                sign_recovery = float(np.mean(x < 0))
            else:
                sign_recovery = float("nan")

            alignment_mean = (
                float(np.mean(align_draws[:, k]))
                if active[k] and identifiable[k]
                else float("nan")
            )
            alignment_q05 = (
                float(np.quantile(align_draws[:, k], 0.05))
                if active[k] and identifiable[k]
                else float("nan")
            )

            # True nearest-mode gap.
            gaps = [
                abs(float(eta_true[k] - eta_true[j]))
                for j in range(core.D)
                if j != k
            ]
            min_gap = float(min(gaps))

            direction_rows.append({
                "dataset_seed": int(dataset_seed),
                "n_obs": int(n_obs),
                "condition": condition.name,
                "family": condition.family,
                "target_effect": float(condition.target_effect),
                "edge_index": e,
                "edge": edge,
                "mode_index_true_matched": k,
                "eta_true": float(eta_true[k]),
                "eta_post_mean": float(np.mean(x)),
                "eta_post_median": float(np.median(x)),
                "eta_ci_low": float(lo),
                "eta_ci_high": float(hi),
                "eta_truth_covered": bool(lo <= eta_true[k] <= hi),
                "eta_abs_error_post_mean": float(
                    abs(np.mean(x) - eta_true[k])
                ),
                "p_eta_positive": float(np.mean(x > 0)),
                "p_eta_negative": float(np.mean(x < 0)),
                "true_active_mode": bool(active[k]),
                "true_mode_identifiable": bool(identifiable[k]),
                "true_mode_min_eta_gap": min_gap,
                "sign_recovery_probability": sign_recovery,
                "direction_alignment_mean": alignment_mean,
                "direction_alignment_q05": alignment_q05,
            })

    edge_df = pd.DataFrame(edge_rows)
    dir_df = pd.DataFrame(direction_rows)

    changed = edge_df["planted_changed"].astype(bool)
    called = edge_df["posterior_change_call"].astype(bool)
    tp = int(np.sum(changed & called))
    fp = int(np.sum((~changed) & called))
    fn = int(np.sum(changed & (~called)))
    tn = int(np.sum((~changed) & (~called)))

    sensitivity = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    precision = tp / (tp + fp) if tp + fp else float("nan")

    if len(dir_df):
        active_ident = (
            dir_df["true_active_mode"].astype(bool)
            & dir_df["true_mode_identifiable"].astype(bool)
        )
        active_any = dir_df["true_active_mode"].astype(bool)
    else:
        active_ident = np.asarray([], dtype=bool)
        active_any = np.asarray([], dtype=bool)

    summary = {
        "dataset_seed": int(dataset_seed),
        "n_obs": int(n_obs),
        "condition": condition.name,
        "family": condition.family,
        "target_effect": float(condition.target_effect),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "mean_separation_score_changed_edges": (
            float(edge_df.loc[changed, "null_calibrated_separation_score"].mean())
            if np.any(changed)
            else float("nan")
        ),
        "mean_separation_score_unchanged_edges": (
            float(edge_df.loc[~changed, "null_calibrated_separation_score"].mean())
            if np.any(~changed)
            else float("nan")
        ),
        "mean_p_above_null_q_changed_edges": (
            float(edge_df.loc[changed, "p_D_candidate_gt_null_q"].mean())
            if np.any(changed)
            else float("nan")
        ),
        "mean_p_above_null_q_unchanged_edges": (
            float(edge_df.loc[~changed, "p_D_candidate_gt_null_q"].mean())
            if np.any(~changed)
            else float("nan")
        ),
        "D_mean_abs_error_changed_edges": (
            float(edge_df.loc[changed, "D_abs_error_post_mean"].mean())
            if np.any(changed)
            else float("nan")
        ),
        "D_coverage_nonzero_changed_edges": (
            float(
                pd.to_numeric(
                    edge_df.loc[changed, "D_coverage_nonzero_only"],
                    errors="coerce",
                ).mean()
            )
            if np.any(changed)
            else float("nan")
        ),
        "trace_delta_coverage": float(
            edge_df["trace_delta_truth_covered"].mean()
        ),
        "eta_coverage_active_modes": (
            float(dir_df.loc[active_any, "eta_truth_covered"].mean())
            if len(dir_df) and np.any(active_any)
            else float("nan")
        ),
        "sign_recovery_active_modes": (
            finite_mean(
                dir_df.loc[
                    active_any, "sign_recovery_probability"
                ].to_numpy(float)
            )
            if len(dir_df) and np.any(active_any)
            else float("nan")
        ),
        "direction_alignment_active_identifiable_modes": (
            finite_mean(
                dir_df.loc[
                    active_ident, "direction_alignment_mean"
                ].to_numpy(float)
            )
            if len(dir_df) and np.any(active_ident)
            else float("nan")
        ),
    }

    return edge_df, dir_df, summary


# =============================================================================
# Null-repeat comparison summary
# =============================================================================

def null_repeat_edge_results(
    dataset_seed: int,
    n_obs: int,
    null_distances: Array,
    cfg: ExperimentConfig,
) -> pd.DataFrame:
    """
    Self-calibration rows for C0 vs C0_null_repeat.

    We do NOT use a fixed D threshold to call change.
    The self-separation score compares two resamples from the same null
    distribution and should be near 0.5.
    """
    rng = np.random.default_rng(
        derived_seed(dataset_seed, n_obs, 771991)
    )
    rows: List[Dict[str, Any]] = []

    for e, edge in enumerate(EDGE_LABELS):
        d = np.asarray(null_distances[:, e], dtype=float)
        a = rng.choice(d, size=len(d), replace=True)
        b = rng.choice(d, size=len(d), replace=True)
        sep = float(np.mean(a > b))
        q = float(np.quantile(d, cfg.null_quantile))

        row = {
            "dataset_seed": int(dataset_seed),
            "n_obs": int(n_obs),
            "condition": "C0_null_repeat",
            "family": "null",
            "target_effect": 0.0,
            "edge_index": e,
            "edge": edge,
            "planted_changed": False,
            "D_true": 0.0,
            "D_post_mean": float(np.mean(d)),
            "D_post_median": float(np.median(d)),
            "D_ci_low": float(
                np.quantile(d, 0.5 * (1 - cfg.credible_level))
            ),
            "D_ci_high": float(
                np.quantile(d, 1 - 0.5 * (1 - cfg.credible_level))
            ),
            "D_coverage_nonzero_only": np.nan,
            "D_abs_error_post_mean": np.nan,
            "D_posterior_mean_matrix_distance": np.nan,
            "null_D_mean": float(np.mean(d)),
            "null_D_median": float(np.median(d)),
            "null_D_q": q,
            "null_quantile_level": cfg.null_quantile,
            "null_calibrated_separation_score": sep,
            "p_D_candidate_gt_null_q": float(np.mean(d > q)),
            "separation_cutoff": cfg.separation_cutoff,
            "posterior_change_call": bool(sep >= cfg.separation_cutoff),
            "TP": False,
            "FP": bool(sep >= cfg.separation_cutoff),
            "FN": False,
            "TN": bool(sep < cfg.separation_cutoff),
            "distance_excess_mean_over_null": 0.0,
            "distance_ratio_median_to_null": 1.0,
            "trace_delta_true": 0.0,
            "trace_delta_post_mean": np.nan,
            "trace_delta_ci_low": np.nan,
            "trace_delta_ci_high": np.nan,
            "trace_delta_truth_covered": np.nan,
        }
        for delta in cfg.fixed_deltas:
            row[f"p_D_gt_{safe_float_tag(delta)}"] = float(
                np.mean(d > delta)
            )
        rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
# Aggregation
# =============================================================================

def pooled_rate(num: pd.Series, den_mask: pd.Series) -> float:
    mask = den_mask.astype(bool)
    if not np.any(mask):
        return float("nan")
    return float(np.mean(num.loc[mask].astype(bool)))


def detection_boundary_summary(edge_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate by n, family and target effect.

    Only comparisons whose required baseline/null/candidate fits passed the
    diagnostic gate are used.  This prevents failed chains from contaminating
    the reported detection boundary.
    """
    edge_df = edge_df.copy()
    if "required_condition_diagnostics_pass" in edge_df.columns:
        edge_df = edge_df.loc[
            edge_df["required_condition_diagnostics_pass"].astype(bool)
        ].copy()

    rows: List[Dict[str, Any]] = []

    group_cols = ["n_obs", "family", "target_effect"]
    for keys, g in edge_df.groupby(group_cols, sort=True):
        n_obs, family, target_effect = keys
        changed = g["planted_changed"].astype(bool)
        called = g["posterior_change_call"].astype(bool)

        tp = int(np.sum(changed & called))
        fp = int(np.sum((~changed) & called))
        fn = int(np.sum(changed & (~called)))
        tn = int(np.sum((~changed) & (~called)))

        rows.append({
            "n_obs": int(n_obs),
            "family": family,
            "target_effect": float(target_effect),
            "n_datasets": int(g["dataset_seed"].nunique()),
            "n_edge_comparisons": int(len(g)),
            "n_changed_edge_comparisons": int(np.sum(changed)),
            "n_unchanged_edge_comparisons": int(np.sum(~changed)),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "sensitivity": (
                tp / (tp + fn) if tp + fn else float("nan")
            ),
            "specificity": (
                tn / (tn + fp) if tn + fp else float("nan")
            ),
            "precision": (
                tp / (tp + fp) if tp + fp else float("nan")
            ),
            "mean_separation_score_changed": (
                float(
                    g.loc[
                        changed,
                        "null_calibrated_separation_score",
                    ].mean()
                )
                if np.any(changed)
                else float("nan")
            ),
            "mean_separation_score_unchanged": (
                float(
                    g.loc[
                        ~changed,
                        "null_calibrated_separation_score",
                    ].mean()
                )
                if np.any(~changed)
                else float("nan")
            ),
            "mean_p_above_null_q_changed": (
                float(
                    g.loc[
                        changed,
                        "p_D_candidate_gt_null_q",
                    ].mean()
                )
                if np.any(changed)
                else float("nan")
            ),
            "mean_p_above_null_q_unchanged": (
                float(
                    g.loc[
                        ~changed,
                        "p_D_candidate_gt_null_q",
                    ].mean()
                )
                if np.any(~changed)
                else float("nan")
            ),
            "mean_D_true_changed": (
                float(g.loc[changed, "D_true"].mean())
                if np.any(changed)
                else float("nan")
            ),
            "mean_D_post_changed": (
                float(g.loc[changed, "D_post_mean"].mean())
                if np.any(changed)
                else float("nan")
            ),
            "mean_D_abs_error_changed": (
                float(g.loc[changed, "D_abs_error_post_mean"].mean())
                if np.any(changed)
                else float("nan")
            ),
            "D_coverage_nonzero_changed": (
                float(
                    pd.to_numeric(
                        g.loc[
                            changed,
                            "D_coverage_nonzero_only",
                        ],
                        errors="coerce",
                    ).mean()
                )
                if np.any(changed)
                else float("nan")
            ),
        })

    return pd.DataFrame(rows)


def aggregate_null_summary(null_df: pd.DataFrame) -> pd.DataFrame:
    null_df = null_df.copy()
    if "required_condition_diagnostics_pass" in null_df.columns:
        null_df = null_df.loc[
            null_df["required_condition_diagnostics_pass"].astype(bool)
        ].copy()

    rows: List[Dict[str, Any]] = []

    for keys, g in null_df.groupby(
        ["n_obs", "edge_index", "edge"], sort=True
    ):
        n_obs, e, edge = keys
        rows.append({
            "n_obs": int(n_obs),
            "edge_index": int(e),
            "edge": edge,
            "n_datasets": int(g["dataset_seed"].nunique()),
            "null_D_mean_across_datasets": float(g["null_D_mean"].mean()),
            "null_D_mean_sample_sd": finite_sd(g["null_D_mean"]),
            "null_D_q_across_datasets_mean": float(
                g["null_D_quantile"].mean()
            ),
            "null_D_q_across_datasets_sample_sd": finite_sd(
                g["null_D_quantile"]
            ),
            "null_self_separation_mean": float(
                g["null_self_separation_score"].mean()
            ),
            "null_self_separation_sample_sd": finite_sd(
                g["null_self_separation_score"]
            ),
        })

    return pd.DataFrame(rows)


def aggregate_direction_summary(dir_df: pd.DataFrame) -> pd.DataFrame:
    if len(dir_df) == 0:
        return pd.DataFrame()

    dir_df = dir_df.copy()
    if "required_condition_diagnostics_pass" in dir_df.columns:
        dir_df = dir_df.loc[
            dir_df["required_condition_diagnostics_pass"].astype(bool)
        ].copy()
    if len(dir_df) == 0:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []

    for keys, g in dir_df.groupby(
        [
            "n_obs",
            "family",
            "target_effect",
            "edge_index",
            "edge",
            "mode_index_true_matched",
        ],
        sort=True,
    ):
        n_obs, family, effect, e, edge, mode = keys
        active = g["true_active_mode"].astype(bool)
        ident = g["true_mode_identifiable"].astype(bool)
        active_ident = active & ident

        rows.append({
            "n_obs": int(n_obs),
            "family": family,
            "target_effect": float(effect),
            "edge_index": int(e),
            "edge": edge,
            "mode_index_true_matched": int(mode),
            "n_datasets": int(g["dataset_seed"].nunique()),
            "active_rate": float(np.mean(active)),
            "identifiable_rate": float(np.mean(ident)),
            "eta_true_mean": float(g["eta_true"].mean()),
            "eta_post_mean_across_datasets": float(
                g["eta_post_mean"].mean()
            ),
            "eta_abs_error_mean": float(
                g["eta_abs_error_post_mean"].mean()
            ),
            "eta_coverage_rate": float(
                g["eta_truth_covered"].mean()
            ),
            "sign_recovery_probability_mean": (
                finite_mean(
                    g.loc[
                        active,
                        "sign_recovery_probability",
                    ].to_numpy(float)
                )
                if np.any(active)
                else float("nan")
            ),
            "direction_alignment_mean": (
                finite_mean(
                    g.loc[
                        active_ident,
                        "direction_alignment_mean",
                    ].to_numpy(float)
                )
                if np.any(active_ident)
                else float("nan")
            ),
            "direction_alignment_q05_mean": (
                finite_mean(
                    g.loc[
                        active_ident,
                        "direction_alignment_q05",
                    ].to_numpy(float)
                )
                if np.any(active_ident)
                else float("nan")
            ),
        })

    return pd.DataFrame(rows)


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Corrected Experiment A: null-calibrated structural-change "
            "detection with sample-size/effect-size sweep."
        )
    )
    parser.add_argument(
        "--profile",
        choices=["smoke", "pilot", "paper"],
        default="pilot",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_SEEDS),
    )
    parser.add_argument(
        "--sample-sizes",
        nargs="+",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--effect-sizes",
        nargs="+",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--families",
        nargs="+",
        choices=["sparse", "orientation"],
        default=None,
    )
    parser.add_argument("--no-mixed", action="store_true")
    parser.add_argument("--mixed-effect-size", type=float, default=None)

    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--h-at-200", type=float, default=None)
    parser.add_argument("--n-chains", type=int, default=None)
    parser.add_argument("--burn-in", type=int, default=None)
    parser.add_argument("--retained", type=int, default=None)
    parser.add_argument("--thin", type=int, default=None)
    parser.add_argument("--comparison-draws", type=int, default=None)
    parser.add_argument("--direction-draws", type=int, default=None)

    parser.add_argument("--separation-cutoff", type=float, default=None)
    parser.add_argument("--null-quantile", type=float, default=None)
    parser.add_argument("--eta-active-threshold", type=float, default=None)
    parser.add_argument("--mode-gap-threshold", type=float, default=None)
    parser.add_argument(
        "--fixed-deltas",
        nargs="+",
        type=float,
        default=None,
    )

    parser.add_argument("--no-save-samples", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def apply_overrides(
    cfg: ExperimentConfig,
    args: argparse.Namespace,
) -> ExperimentConfig:
    updates: Dict[str, Any] = {}

    if args.sample_sizes is not None:
        updates["sample_sizes"] = tuple(
            sorted(set(int(x) for x in args.sample_sizes))
        )
    if args.effect_sizes is not None:
        updates["effect_sizes"] = tuple(
            sorted(set(float(x) for x in args.effect_sizes))
        )
    if args.families is not None:
        updates["families"] = tuple(args.families)
    if args.no_mixed:
        updates["include_mixed"] = False
    if args.mixed_effect_size is not None:
        updates["mixed_effect_size"] = float(args.mixed_effect_size)

    direct = {
        "output_dir": args.output_dir,
        "h_at_200": args.h_at_200,
        "n_chains": args.n_chains,
        "burn_in": args.burn_in,
        "retained": args.retained,
        "thin": args.thin,
        "comparison_draws": args.comparison_draws,
        "direction_draws": args.direction_draws,
        "separation_cutoff": args.separation_cutoff,
        "null_quantile": args.null_quantile,
        "eta_active_threshold": args.eta_active_threshold,
        "mode_gap_threshold": args.mode_gap_threshold,
    }
    for key, value in direct.items():
        if value is not None:
            updates[key] = value

    if args.fixed_deltas is not None:
        updates["fixed_deltas"] = tuple(
            sorted(set(float(x) for x in args.fixed_deltas))
        )
    if args.no_save_samples:
        updates["save_samples"] = False

    out = replace(cfg, **updates)
    out.validate()
    return out


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    args = parse_args()
    cfg = apply_overrides(make_config(args.profile), args)
    out_root = REPO_ROOT / cfg.output_dir
    out_root.mkdir(parents=True, exist_ok=True)

    config_payload = {
        **asdict(cfg),
        "dataset_seeds": [int(s) for s in args.seeds],
        "scenario_hash": scenario_hash(cfg),
        "edge_labels": list(EDGE_LABELS),
        "primary_detection_statistic": (
            "R_e = P(D_candidate > D_null) from independent MC pairing"
        ),
        "primary_change_call": (
            f"R_e >= {cfg.separation_cutoff}"
        ),
        "fixed_delta_probabilities": "descriptive only",
        "sample_sizes_nested_within_replicate": True,
    }
    write_json(out_root / "experiment_config.json", config_payload)

    print("=" * 112)
    print("EXPERIMENT A v2 — NULL-CALIBRATED CONTROLLED STRUCTURAL CHANGE")
    print("=" * 112)
    print(f"repository        : {REPO_ROOT}")
    print(f"profile           : {cfg.profile}")
    print(f"replicate seeds   : {tuple(args.seeds)}")
    print(f"sample sizes      : {cfg.sample_sizes}")
    print(f"effect sizes      : {cfg.effect_sizes}")
    print(f"families          : {cfg.families}")
    print(
        f"mixed condition   : "
        f"{'yes, D='+str(cfg.mixed_effect_size) if cfg.include_mixed else 'no'}"
    )
    print(
        f"prior             : nu={cfg.nu:g}, Psi={cfg.psi_scale:g} I, "
        f"E[W_e]={cfg.nu * cfg.psi_scale:g} I"
    )
    print(
        f"MCMC              : chains={cfg.n_chains}, burn={cfg.burn_in}, "
        f"retained={cfg.retained}, thin={cfg.thin}"
    )
    print(
        f"h(n)              : {cfg.h_at_200:g} * 200/n"
    )
    print(
        f"null calibration  : q={cfg.null_quantile:g}, "
        f"change call R_e>={cfg.separation_cutoff:g}"
    )
    print(f"output            : {out_root}")
    print("=" * 112)

    all_condition_diag: List[Dict[str, Any]] = []
    all_null_tables: List[pd.DataFrame] = []
    all_edge_tables: List[pd.DataFrame] = []
    all_dir_tables: List[pd.DataFrame] = []
    all_comparison_summaries: List[Dict[str, Any]] = []

    t0 = time.perf_counter()

    for rep_index, dataset_seed in enumerate(args.seeds):
        print("\n" + "#" * 112)
        print(
            f"REPLICATE {rep_index+1}/{len(args.seeds)} — "
            f"dataset_seed={dataset_seed}"
        )
        print("#" * 112)

        seed_dir = out_root / f"seed_{dataset_seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        truth_rng = np.random.default_rng(int(dataset_seed))
        baseline_truth = core.generate_planted_weights(
            truth_rng, scale=cfg.truth_scale
        )
        conditions = build_conditions(baseline_truth, cfg)

        truth_df = truth_manifest(
            baseline_truth, conditions, int(dataset_seed)
        )
        truth_df.to_csv(seed_dir / "truth_manifest.csv", index=False)

        condition_meta = {
            c.name: {
                "family": c.family,
                "target_effect": c.target_effect,
                **c.metadata,
            }
            for c in conditions
        }
        write_json(seed_dir / "condition_metadata.json", condition_meta)

        max_n = max(cfg.sample_sizes)
        nested_data = simulate_nested_condition_data(
            conditions=conditions,
            max_n=max_n,
            rho=cfg.rho,
            dataset_seed=int(dataset_seed),
        )

        condition_lookup = {c.name: c for c in conditions}

        for n_obs in cfg.sample_sizes:
            print("\n" + "-" * 112)
            print(
                f"SAMPLE SIZE n={n_obs} — step size h={cfg.step_size(n_obs):.6g}"
            )
            print("-" * 112)

            n_dir = seed_dir / f"n_{n_obs}"
            n_dir.mkdir(parents=True, exist_ok=True)

            fits: Dict[str, Dict[str, Any]] = {}

            for condition_index, condition in enumerate(conditions):
                print(
                    f"\n    CONDITION {condition_index+1}/{len(conditions)}: "
                    f"{condition.name}"
                )
                out = n_dir / f"condition_{condition.name}"
                result = fit_condition(
                    cfg=cfg,
                    dataset_seed=int(dataset_seed),
                    replicate_index=rep_index,
                    n_obs=int(n_obs),
                    condition_index=condition_index,
                    condition=condition,
                    data=nested_data[condition.name],
                    out=out,
                    force=args.force,
                )
                fits[condition.name] = result

                summary = result["summary"]
                d = summary["diagnostics"]
                s = summary["sampler"]
                row = {
                    "dataset_seed": int(dataset_seed),
                    "n_obs": int(n_obs),
                    "condition": condition.name,
                    "family": condition.family,
                    "target_effect": float(condition.target_effect),
                    "step_size": float(s["step_size"]),
                    "production_acceptance_mean": float(
                        np.mean(s["production_acceptance_by_chain"])
                    ),
                    "max_rank_split_rhat": float(
                        d["max_rank_split_rhat"]
                    ),
                    "min_ess": float(d["min_ess"]),
                    "max_numerical_failure_rate": float(
                        d["max_numerical_failure_rate"]
                    ),
                    "diagnostic_pass": bool(d["gate_pass"]),
                }
                all_condition_diag.append(row)
                print(
                    f"      [condition] acc={row['production_acceptance_mean']:.3f}, "
                    f"maxRhat={row['max_rank_split_rhat']:.4f}, "
                    f"minESS={row['min_ess']:.1f}, "
                    f"pass={row['diagnostic_pass']}"
                )

            # -------------------------------------------------------------
            # Build the finite-sample null distance distribution.
            # -------------------------------------------------------------
            comp_dir = n_dir / "comparisons"
            comp_dir.mkdir(parents=True, exist_ok=True)

            baseline_fit = fits["C0_baseline"]
            null_fit = fits["C0_null_repeat"]

            null_rng = np.random.default_rng(
                derived_seed(dataset_seed, n_obs, 44001)
            )
            null_distances, _, _ = draw_product_distances(
                baseline_fit["pooled"],
                null_fit["pooled"],
                cfg.comparison_draws,
                null_rng,
            )

            null_table = null_distance_table(
                dataset_seed=int(dataset_seed),
                n_obs=int(n_obs),
                null_draws=null_distances,
                cfg=cfg,
            )
            null_required_pass = bool(
                baseline_fit["summary"]["diagnostics"]["gate_pass"]
                and null_fit["summary"]["diagnostics"]["gate_pass"]
            )
            null_table["required_condition_diagnostics_pass"] = (
                null_required_pass
            )
            null_table.to_csv(
                comp_dir / "null_distance_calibration.csv",
                index=False,
            )
            all_null_tables.append(null_table)

            null_edge_rows = null_repeat_edge_results(
                dataset_seed=int(dataset_seed),
                n_obs=int(n_obs),
                null_distances=null_distances,
                cfg=cfg,
            )
            null_edge_rows["required_condition_diagnostics_pass"] = (
                null_required_pass
            )
            all_edge_tables.append(null_edge_rows)

            # -------------------------------------------------------------
            # Compare every non-null condition against baseline.
            # -------------------------------------------------------------
            candidates = [
                c
                for c in conditions
                if c.name not in {"C0_baseline", "C0_null_repeat"}
            ]

            for candidate_index, condition in enumerate(candidates):
                print(
                    f"\n    COMPARISON: C0_baseline vs {condition.name}"
                )
                cmp_rng = np.random.default_rng(
                    derived_seed(
                        dataset_seed, n_obs, candidate_index, 55031
                    )
                )
                candidate_distances, _, _ = draw_product_distances(
                    baseline_fit["pooled"],
                    fits[condition.name]["pooled"],
                    cfg.comparison_draws,
                    cmp_rng,
                )

                edge_df, dir_df, cmp_summary = (
                    compare_candidate_to_baseline(
                        dataset_seed=int(dataset_seed),
                        n_obs=int(n_obs),
                        baseline_truth=baseline_truth,
                        condition=condition,
                        pooled_baseline=baseline_fit["pooled"],
                        pooled_candidate=fits[condition.name]["pooled"],
                        candidate_distances=candidate_distances,
                        null_distances=null_distances,
                        cfg=cfg,
                        comparison_seed=derived_seed(
                            dataset_seed,
                            n_obs,
                            candidate_index,
                            66071,
                        ),
                    )
                )

                both_pass = bool(
                    baseline_fit["summary"]["diagnostics"]["gate_pass"]
                    and fits[condition.name]["summary"]["diagnostics"]["gate_pass"]
                    and null_fit["summary"]["diagnostics"]["gate_pass"]
                )
                edge_df["required_condition_diagnostics_pass"] = both_pass
                if len(dir_df):
                    dir_df["required_condition_diagnostics_pass"] = both_pass
                cmp_summary["required_condition_diagnostics_pass"] = both_pass

                stem = f"C0_baseline__vs__{condition.name}"
                edge_df.to_csv(
                    comp_dir / f"{stem}_edge_change.csv",
                    index=False,
                )
                if len(dir_df):
                    dir_df.to_csv(
                        comp_dir / f"{stem}_directional.csv",
                        index=False,
                    )
                write_json(
                    comp_dir / f"{stem}_summary.json",
                    cmp_summary,
                )

                all_edge_tables.append(edge_df)
                if len(dir_df):
                    all_dir_tables.append(dir_df)
                all_comparison_summaries.append(cmp_summary)

                print(
                    f"      TP/FP/FN/TN="
                    f"{cmp_summary['TP']}/{cmp_summary['FP']}/"
                    f"{cmp_summary['FN']}/{cmp_summary['TN']}, "
                    f"sens={cmp_summary['sensitivity']:.3f}, "
                    f"spec={cmp_summary['specificity']:.3f}, "
                    f"R_changed={cmp_summary['mean_separation_score_changed_edges']:.3f}, "
                    f"R_unchanged={cmp_summary['mean_separation_score_unchanged_edges']:.3f}"
                )

    # =========================================================================
    # Aggregate
    # =========================================================================
    condition_diag_df = pd.DataFrame(all_condition_diag)
    null_all = pd.concat(all_null_tables, ignore_index=True)
    edge_all = pd.concat(all_edge_tables, ignore_index=True)
    dir_all = (
        pd.concat(all_dir_tables, ignore_index=True)
        if all_dir_tables
        else pd.DataFrame()
    )
    comparison_df = pd.DataFrame(all_comparison_summaries)

    condition_diag_df.to_csv(
        out_root / "condition_diagnostics.csv", index=False
    )
    null_all.to_csv(
        out_root / "null_distance_results.csv", index=False
    )
    edge_all.to_csv(
        out_root / "edge_change_results.csv", index=False
    )
    if len(dir_all):
        dir_all.to_csv(
            out_root / "directional_results.csv", index=False
        )
    comparison_df.to_csv(
        out_root / "comparison_summary_by_dataset.csv", index=False
    )

    boundary_df = detection_boundary_summary(edge_all)
    null_summary_df = aggregate_null_summary(null_all)
    direction_summary_df = aggregate_direction_summary(dir_all)

    boundary_df.to_csv(
        out_root / "detection_boundary_summary.csv", index=False
    )
    null_summary_df.to_csv(
        out_root / "null_distance_summary.csv", index=False
    )
    if len(direction_summary_df):
        direction_summary_df.to_csv(
            out_root / "directional_summary.csv", index=False
        )

    n_pass = int(condition_diag_df["diagnostic_pass"].sum())
    n_total = len(condition_diag_df)
    runtime = time.perf_counter() - t0

    summary = {
        "experiment": (
            "Experiment A v2 — null-calibrated controlled structural change"
        ),
        "profile": cfg.profile,
        "dataset_seeds": [int(s) for s in args.seeds],
        "sample_sizes": list(cfg.sample_sizes),
        "effect_sizes": list(cfg.effect_sizes),
        "families": list(cfg.families),
        "include_mixed": cfg.include_mixed,
        "mixed_effect_size": cfg.mixed_effect_size,
        "n_independent_replicates": len(args.seeds),
        "prior": {
            "nu": cfg.nu,
            "psi_scale": cfg.psi_scale,
            "prior_mean_multiple_of_I": cfg.nu * cfg.psi_scale,
        },
        "primary_change_evidence": {
            "statistic": (
                "R_e = P(D_candidate > D_null) estimated by independent MC pairing"
            ),
            "cutoff": cfg.separation_cutoff,
            "null_quantile_level": cfg.null_quantile,
            "fixed_delta_probabilities": "descriptive only",
        },
        "direction_matching": {
            "method": (
                "maximum total sign-invariant A-metric alignment over all mode permutations"
            ),
            "eta_active_threshold": cfg.eta_active_threshold,
            "mode_gap_threshold": cfg.mode_gap_threshold,
        },
        "diagnostics": {
            "condition_runs_passing": n_pass,
            "condition_runs_total": n_total,
            "rhat_threshold": cfg.rhat_threshold,
            "min_ess_threshold": cfg.min_ess_threshold,
        },
        "runtime_sec": float(runtime),
    }
    write_json(out_root / "experiment_summary.json", summary)

    print("\n" + "=" * 112)
    print("EXPERIMENT A v2 COMPLETE")
    print("=" * 112)
    print(
        f"condition diagnostic gate : {n_pass}/{n_total} fits passed"
    )

    print("\nDetection-boundary summary:")
    display_cols = [
        "n_obs",
        "family",
        "target_effect",
        "sensitivity",
        "specificity",
        "mean_separation_score_changed",
        "mean_separation_score_unchanged",
        "mean_D_true_changed",
        "mean_D_post_changed",
    ]
    available = [c for c in display_cols if c in boundary_df.columns]
    print(
        boundary_df[available].to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )

    print("\nNull-distance scale:")
    null_display = (
        null_summary_df.groupby("n_obs", as_index=False)
        .agg(
            null_D_mean=("null_D_mean_across_datasets", "mean"),
            null_q_mean=("null_D_q_across_datasets_mean", "mean"),
            self_sep=("null_self_separation_mean", "mean"),
        )
    )
    print(
        null_display.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )

    print(f"\noutputs: {out_root}")
    print(f"runtime: {runtime/60.0:.1f} min")
    print("=" * 112)


if __name__ == "__main__":
    main()
