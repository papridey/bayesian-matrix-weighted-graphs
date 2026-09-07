"""
gene_module_conemala_core.py
============================
Corrected, self-contained core for the *controlled gene-module* posterior.

This file deliberately contains NO TCGA downloading or patient stratification.
Its job is to provide one unambiguous model/sampler implementation that the
future controlled experiment (Experiment A) and the real TCGA analysis can
both reuse.

Model
-----
Five gene modules, each carrying d=3 variables, are connected by six fixed
module edges.  Every edge e carries an SPD matrix W_e in S_{++}^d.  The
block graph precision is

    Q(W) = rho I + sum_e B_e W_e B_e^T.

For observations y_r in R^{md},

    y_r | W ~ N(0, Q(W)^{-1}),

with S = n^{-1} sum_r y_r y_r^T.  The edge prior is Wishart with scale Psi
and degrees of freedom nu, *relative to Lebesgue measure*:

    p_Leb(W_e) proportional to
        det(W_e)^((nu-d-1)/2) exp[-1/2 tr(Psi^{-1} W_e)].

Hence the intended Lebesgue posterior is

    log pi_Leb(W|Y)
      = n/2 [log det Q(W) - tr(S Q(W))]
        + sum_e [(nu-d-1)/2 log det W_e
                 - 1/2 tr(Psi^{-1} W_e)] + const.

ConeMALA is written relative to product affine-invariant Riemannian (AIRM)
volume.  The equivalent intrinsic potential is

    Phi(W)
      = n/2 [tr(S Q(W)) - log det Q(W)]
        - nu/2 sum_e log det W_e
        + 1/2 sum_e tr(Psi^{-1} W_e).

The coefficient -nu/2 is the Wishart determinant term PLUS the
Lebesgue-to-AIRM reference-measure conversion.  It is not an extra prior.

The exact product-AIRM proposal is

    M_e = -h W_e^{1/2} G_e W_e^{1/2},
    S_e = M_e + sqrt(2h) Z_e,     Z_e ~ N_sym(0,I),
    W'_e = W_e^{1/2} exp(S_e) W_e^{1/2},

where G_e = grad_{W_e} Phi.  The joint MH correction uses the exponential-map
Jacobian relative to AIRM volume.  No proposal is projected back to the SPD
cone: the exponential map already produces an SPD matrix.  Projection is used
only for constructing safe initial values / planted truth.

Why this file replaces the older gene-module variants
-------------------------------------------------------
* It uses the SAME Wishart-family posterior in the model, score, intrinsic
  potential, and MH acceptance ratio.
* It removes the inconsistent AIRM-distance prior that appeared in some later
  gene-module scripts.
* It uses the exact Metropolis-adjusted product-AIRM kernel rather than the
  older unadjusted/retraction testbed sampler.
* It distinguishes the intended Lebesgue posterior from the equivalent AIRM
  intrinsic potential explicitly.
* It uses one factorization of Q(W) plus a shared solve for all edge scores.
* Synthetic observations are generated from the stated zero-mean Gaussian
  model without re-centering them afterward.

Current scope
-------------
This file finishes the corrected single-context gene-module core only.
Experiment A (two planted contexts and known structural deformation) should be
implemented as a separate script importing this module, rather than modifying
this core.

Dependencies
------------
    numpy
    pandas
    scipy

Examples
--------
Fast correctness smoke test:

    python gene_module_conemala_core.py --profile smoke

Moderate run:

    python gene_module_conemala_core.py --profile pilot \
        --output-dir results/gene_module_single_context_pilot

Paper-style diagnostic run (still only the single-context sanity experiment):

    python gene_module_conemala_core.py --profile paper \
        --output-dir results/gene_module_single_context_paper

You may override the fixed step size with --step-size.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata


Array = np.ndarray
Edge = Tuple[int, int]
SQRT2 = math.sqrt(2.0)


# =============================================================================
# Fixed biological block structure
# =============================================================================

MODULES: Dict[str, List[str]] = {
    "Immune": ["CD8A", "GZMB", "STAT1"],
    "Metabolic": ["HK2", "PKM", "LDHA"],
    "Structural": ["COL1A1", "FN1", "VIM"],
    "Signalling": ["EGFR", "MAPK1", "MYC"],
    "Epigenetic": ["DNMT1", "EZH2", "HDAC1"],
}
MODULE_NAMES = tuple(MODULES.keys())
GENES = tuple(g for genes in MODULES.values() for g in genes)

# Pentagon ring + Immune--Structural chord, zero based.
MODULE_EDGES: Tuple[Edge, ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 0),
    (0, 2),
)

M = len(MODULE_NAMES)
D = 3
P = M * D
E = len(MODULE_EDGES)


# =============================================================================
# Configuration
# =============================================================================

@dataclass(frozen=True)
class GeneModuleConfig:
    profile: str
    output_dir: str
    n_obs: int
    rho: float
    nu: float
    psi_scale: float
    truth_scale: float
    n_chains: int
    burn_in: int
    retained: int
    thin: int
    step_size: float
    data_seed: int
    chain_seed: int
    save_samples: bool
    credible_level: float = 0.90

    @property
    def psi(self) -> Array:
        return self.psi_scale * np.eye(D)

    def validate(self) -> None:
        if self.profile not in {"smoke", "pilot", "paper"}:
            raise ValueError("profile must be smoke, pilot, or paper")
        if self.n_obs < 2:
            raise ValueError("n_obs must be at least 2")
        if self.rho <= 0.0:
            raise ValueError("rho must be positive")
        if self.nu <= D - 1:
            raise ValueError(f"Wishart nu must exceed d-1={D-1}")
        if self.psi_scale <= 0.0:
            raise ValueError("psi_scale must be positive")
        if self.truth_scale <= 0.0:
            raise ValueError("truth_scale must be positive")
        if self.n_chains < 2:
            raise ValueError("use at least two chains for diagnostics")
        if self.burn_in < 0 or self.retained < 2 or self.thin < 1:
            raise ValueError("invalid burn/retained/thin configuration")
        if self.step_size <= 0.0:
            raise ValueError("step_size must be positive")
        if not (0.0 < self.credible_level < 1.0):
            raise ValueError("credible_level must lie in (0,1)")


def make_config(profile: str, output_dir: Optional[str] = None) -> GeneModuleConfig:
    """Conservative defaults; step sizes are frozen during retained sampling."""
    if profile == "smoke":
        cfg = GeneModuleConfig(
            profile="smoke",
            output_dir=output_dir or "results/gene_module_single_context_smoke",
            n_obs=120,
            rho=0.5,
            nu=D + 2.0,          # same Wishart family as the original gene testbed
            #psi_scale=1.0,
            psi_scale=1.0 / (D + 2.0),
            truth_scale=1.0,
            n_chains=2,
            burn_in=40,
            retained=80,
            thin=2,
            step_size=5.0e-3,
            data_seed=7,
            chain_seed=1000,
            save_samples=True,
        )
    elif profile == "pilot":
        cfg = GeneModuleConfig(
            profile="pilot",
            output_dir=output_dir or "results/gene_module_single_context_pilot",
            n_obs=200,
            rho=0.5,
            nu=5.0,
            #psi_scale=1.0,
           # psi_scale=1.0 / (D + 2.0),
            psi_scale=0.2,
            truth_scale=1.0,
            n_chains=4,
            burn_in=1000,
            retained=2000,
            thin=5,
            step_size=8.0e-3,
            data_seed=7,
            chain_seed=1000,
            save_samples=True,
        )
    elif profile == "paper":
        cfg = GeneModuleConfig(
            profile="paper",
            output_dir=output_dir or "results/gene_module_single_context_paper",
            n_obs=200,
            rho=0.5,
            nu=D + 2.0,
            #psi_scale=1.0,
            psi_scale=1.0 / (D + 2.0),
            truth_scale=1.0,
            n_chains=4,
            burn_in=4000,
            retained=12000,
            thin=10,
            step_size=8.0e-3,
            data_seed=7,
            chain_seed=1000,
            save_samples=True,
        )
    else:
        raise ValueError("profile must be smoke, pilot, or paper")
    cfg.validate()
    return cfg


# =============================================================================
# Symmetric / SPD linear algebra
# =============================================================================

def sym(a: Array) -> Array:
    return 0.5 * (np.asarray(a, dtype=float) + np.asarray(a, dtype=float).T)


def is_spd(a: Array) -> bool:
    try:
        np.linalg.cholesky(sym(a))
        return True
    except np.linalg.LinAlgError:
        return False


def project_spd(a: Array, floor: float = 1e-8) -> Array:
    """For truth/initialization only. Never call this on an MH proposal."""
    vals, vecs = np.linalg.eigh(sym(a))
    vals = np.maximum(vals, floor)
    return sym((vecs * vals) @ vecs.T)


def spd_logdet(a: Array) -> float:
    chol = np.linalg.cholesky(sym(a))
    return float(2.0 * np.sum(np.log(np.diag(chol))))


def spd_inverse(a: Array) -> Array:
    chol = np.linalg.cholesky(sym(a))
    eye = np.eye(a.shape[0])
    y = np.linalg.solve(chol, eye)
    return sym(np.linalg.solve(chol.T, y))


def spd_sqrt_and_inv_sqrt(a: Array) -> Tuple[Array, Array]:
    vals, vecs = np.linalg.eigh(sym(a))
    if np.min(vals) <= 0.0:
        raise np.linalg.LinAlgError("SPD square root requires positive eigenvalues")
    root = sym((vecs * np.sqrt(vals)) @ vecs.T)
    inv_root = sym((vecs * (1.0 / np.sqrt(vals))) @ vecs.T)
    return root, inv_root


def sym_expm(a: Array) -> Array:
    vals, vecs = np.linalg.eigh(sym(a))
    if np.max(vals) > 700.0:
        raise FloatingPointError("matrix exponential overflow")
    return sym((vecs * np.exp(vals)) @ vecs.T)


def sym_logm_spd(a: Array) -> Array:
    vals, vecs = np.linalg.eigh(sym(a))
    if np.min(vals) <= 0.0:
        raise np.linalg.LinAlgError("matrix logarithm requires SPD input")
    return sym((vecs * np.log(vals)) @ vecs.T)


def svec(a: Array) -> Array:
    """Frobenius-orthonormal coordinates on Sym(d)."""
    a = sym(a)
    d = a.shape[0]
    out: List[float] = []
    for i in range(d):
        for j in range(i, d):
            out.append(float(a[i, j]) if i == j else float(SQRT2 * a[i, j]))
    return np.asarray(out)


def smat(v: Array, d: int) -> Array:
    v = np.asarray(v, dtype=float)
    a = np.zeros((d, d), dtype=float)
    k = 0
    for i in range(d):
        for j in range(i, d):
            if i == j:
                a[i, i] = v[k]
            else:
                a[i, j] = a[j, i] = v[k] / SQRT2
            k += 1
    return a


def sample_standard_symmetric(d: int, rng: np.random.Generator) -> Array:
    return smat(rng.standard_normal(d * (d + 1) // 2), d)


def _log_sinhc(x: float) -> float:
    ax = abs(float(x))
    if ax < 1e-4:
        x2 = ax * ax
        return x2 / 6.0 - x2 * x2 / 180.0 + x2 * x2 * x2 / 2835.0
    if ax > 20.0:
        return ax - math.log(2.0 * ax) + math.log1p(-math.exp(-2.0 * ax))
    return math.log(math.sinh(ax) / ax)


def log_spd_exp_jacobian_airm(tangent: Array) -> float:
    """log |det d Exp| relative to AIRM volume in congruence coordinates."""
    eig = np.linalg.eigvalsh(sym(tangent))
    total = 0.0
    for i in range(eig.size):
        for j in range(i + 1, eig.size):
            total += _log_sinhc(0.5 * (eig[i] - eig[j]))
    return float(total)


def reverse_airm_tangent(w_from: Array, w_to: Array) -> Array:
    """T such that w_to = w_from^(1/2) exp(T) w_from^(1/2)."""
    _, inv_root = spd_sqrt_and_inv_sqrt(w_from)
    return sym_logm_spd(sym(inv_root @ w_to @ inv_root))


def log_gaussian_sym(x: Array, mean: Array, variance: float) -> float:
    delta = svec(sym(x) - sym(mean))
    q = delta.size
    return float(
        -0.5 * q * math.log(2.0 * math.pi * variance)
        - 0.5 * np.dot(delta, delta) / variance
    )


def airm_distance(a: Array, b: Array) -> float:
    _, inv_root = spd_sqrt_and_inv_sqrt(a)
    relative = sym(inv_root @ b @ inv_root)
    return float(np.linalg.norm(sym_logm_spd(relative), ord="fro"))


# =============================================================================
# Graph operators
# =============================================================================

def validate_edges(edges: Sequence[Edge], m: int) -> Tuple[Edge, ...]:
    clean: List[Edge] = []
    seen = set()
    for i, j in edges:
        i, j = int(i), int(j)
        if i == j:
            raise ValueError("self-loops are not allowed")
        if not (0 <= i < m and 0 <= j < m):
            raise ValueError(f"edge {(i, j)} outside node range")
        edge = (min(i, j), max(i, j))
        if edge not in seen:
            seen.add(edge)
            clean.append(edge)
    if not clean:
        raise ValueError("at least one edge is required")
    return tuple(clean)


def make_edge_operators(edges: Sequence[Edge], m: int, d: int) -> Tuple[Array, ...]:
    eye_d = np.eye(d)
    ops: List[Array] = []
    p = m * d
    for i, j in edges:
        b = np.zeros((p, d), dtype=float)
        b[i * d : (i + 1) * d, :] = eye_d
        b[j * d : (j + 1) * d, :] = -eye_d
        ops.append(b)
    return tuple(ops)


def precision_from_weights(weights: Array, edge_ops: Sequence[Array], rho: float) -> Array:
    p = edge_ops[0].shape[0]
    q = rho * np.eye(p)
    for e, b in enumerate(edge_ops):
        q += b @ sym(weights[e]) @ b.T
    return sym(q)


# =============================================================================
# Correct Wishart graph posterior
# =============================================================================

@dataclass
class PosteriorEvaluation:
    log_target_lebesgue: float
    phi_intrinsic: float
    score_lebesgue: Array
    grad_phi: Array
    q_matrix: Array
    logdet_q: float


class GeneModulePosterior:
    """
    Gaussian block-graph posterior with independent Wishart edge priors.

    The desired posterior is defined relative to product Lebesgue measure;
    ConeMALA uses the equivalent intrinsic potential relative to product AIRM
    volume.
    """

    def __init__(
        self,
        y: Array,
        edges: Sequence[Edge] = MODULE_EDGES,
        m: int = M,
        d: int = D,
        rho: float = 0.5,
        nu: float = D + 2.0,
        psi: Optional[Array] = None,
    ) -> None:
        self.edges = validate_edges(edges, m)
        self.m = int(m)
        self.d = int(d)
        self.p = self.m * self.d
        self.e_count = len(self.edges)
        self.rho = float(rho)
        self.nu = float(nu)
        if self.nu <= self.d - 1:
            raise ValueError("Wishart nu must satisfy nu > d-1")

        values = np.asarray(y, dtype=float)
        if values.ndim != 2 or values.shape[1] != self.p:
            raise ValueError(f"y must have shape (n,{self.p}), got {values.shape}")
        if not np.all(np.isfinite(values)):
            raise ValueError("y contains non-finite values")
        self.y = values
        self.n = values.shape[0]
        self.s = sym(values.T @ values / self.n)

        self.psi = np.eye(self.d) if psi is None else sym(np.asarray(psi, dtype=float))
        if self.psi.shape != (self.d, self.d) or not is_spd(self.psi):
            raise ValueError("psi must be SPD with shape (d,d)")
        self.psi_inv = spd_inverse(self.psi)
        self.volume_c = 0.5 * (self.d + 1.0)

        self.edge_ops = make_edge_operators(self.edges, self.m, self.d)
        self.bcat = np.concatenate(self.edge_ops, axis=1)
        self.bt_s_b = np.stack(
            [sym(b.T @ self.s @ b) for b in self.edge_ops], axis=0
        )

    def assemble_q(self, weights: Array) -> Array:
        return precision_from_weights(weights, self.edge_ops, self.rho)

    def evaluate(self, weights: Array) -> PosteriorEvaluation:
        w = np.asarray(weights, dtype=float)
        expected = (self.e_count, self.d, self.d)
        if w.shape != expected:
            raise ValueError(f"weights must have shape {expected}, got {w.shape}")

        edge_inv = np.empty_like(w)
        edge_logdet = np.empty(self.e_count)
        for e in range(self.e_count):
            we = sym(w[e])
            chol = np.linalg.cholesky(we)
            edge_logdet[e] = 2.0 * np.sum(np.log(np.diag(chol)))
            eye = np.eye(self.d)
            ytmp = np.linalg.solve(chol, eye)
            edge_inv[e] = sym(np.linalg.solve(chol.T, ytmp))

        q = self.assemble_q(w)
        chol_q = np.linalg.cholesky(q)
        logdet_q = float(2.0 * np.sum(np.log(np.diag(chol_q))))

        # One global factorization and one multi-RHS solve for all Q^{-1} B_e.
        ytmp = np.linalg.solve(chol_q, self.bcat)
        z = np.linalg.solve(chol_q.T, ytmp)

        log_likelihood = 0.5 * self.n * (
            logdet_q - float(np.sum(self.s * q))
        )

        score_lebesgue = np.empty_like(w)
        grad_phi = np.empty_like(w)
        log_prior = 0.0

        for e, b in enumerate(self.edge_ops):
            z_e = z[:, e * self.d : (e + 1) * self.d]
            bt_qinv_b = sym(b.T @ z_e)

            score_like = 0.5 * self.n * (bt_qinv_b - self.bt_s_b[e])
            score_prior = (
                0.5 * (self.nu - self.d - 1.0) * edge_inv[e]
                - 0.5 * self.psi_inv
            )
            score_lebesgue[e] = sym(score_like + score_prior)

            # Phi = -log pi_Leb - volume_c * sum logdet(W_e).
            # Therefore grad Phi = -score_Leb - volume_c W_e^{-1},
            # giving the compact -nu/2 coefficient on W_e^{-1}.
            grad_phi[e] = sym(
                -score_lebesgue[e] - self.volume_c * edge_inv[e]
            )

            log_prior += (
                0.5 * (self.nu - self.d - 1.0) * edge_logdet[e]
                - 0.5 * float(np.trace(self.psi_inv @ w[e]))
            )

        log_target = float(log_likelihood + log_prior)
        phi = float(-log_target - self.volume_c * np.sum(edge_logdet))

        return PosteriorEvaluation(
            log_target_lebesgue=log_target,
            phi_intrinsic=phi,
            score_lebesgue=score_lebesgue,
            grad_phi=grad_phi,
            q_matrix=q,
            logdet_q=logdet_q,
        )

    def log_target_lebesgue(self, weights: Array) -> float:
        return self.evaluate(weights).log_target_lebesgue

    def phi_and_grad(self, weights: Array) -> Tuple[float, Array]:
        ev = self.evaluate(weights)
        return ev.phi_intrinsic, ev.grad_phi


# =============================================================================
# Exact product-AIRM ConeMALA
# =============================================================================

@dataclass
class ChainResult:
    samples: Array
    acceptance: float
    burn_acceptance: float
    numerical_failure_rate: float
    runtime_sec: float


def _cone_transition(
    posterior: GeneModulePosterior,
    w: Array,
    phi: float,
    grad_phi: Array,
    h: float,
    rng: np.random.Generator,
) -> Tuple[Array, float, Array, bool, bool]:
    try:
        proposal = np.empty_like(w)
        tangents: List[Array] = []
        means: List[Array] = []

        for e in range(posterior.e_count):
            root, _ = spd_sqrt_and_inv_sqrt(w[e])
            mean = -h * sym(root @ grad_phi[e] @ root)
            tangent = sym(
                mean + math.sqrt(2.0 * h) * sample_standard_symmetric(posterior.d, rng)
            )
            proposal[e] = sym(root @ sym_expm(tangent) @ root)
            # Deliberately no projection: Exp maps to SPD exactly.
            np.linalg.cholesky(proposal[e])
            means.append(mean)
            tangents.append(tangent)

        phi_prop, grad_prop = posterior.phi_and_grad(proposal)
        if not np.isfinite(phi_prop):
            return w, phi, grad_phi, False, True

        logq_fwd = 0.0
        logq_rev = 0.0
        for e in range(posterior.e_count):
            logq_fwd += (
                log_gaussian_sym(tangents[e], means[e], 2.0 * h)
                - log_spd_exp_jacobian_airm(tangents[e])
            )

            reverse_tangent = reverse_airm_tangent(proposal[e], w[e])
            root_prop, _ = spd_sqrt_and_inv_sqrt(proposal[e])
            reverse_mean = -h * sym(root_prop @ grad_prop[e] @ root_prop)
            logq_rev += (
                log_gaussian_sym(reverse_tangent, reverse_mean, 2.0 * h)
                - log_spd_exp_jacobian_airm(reverse_tangent)
            )

        log_alpha = (-phi_prop + logq_rev) - (-phi + logq_fwd)
        if math.log(rng.uniform()) < min(0.0, log_alpha):
            return proposal, phi_prop, grad_prop, True, False
        return w, phi, grad_phi, False, False

    except (
        np.linalg.LinAlgError,
        FloatingPointError,
        OverflowError,
        ValueError,
    ):
        return w, phi, grad_phi, False, True


def run_conemala_chain(
    posterior: GeneModulePosterior,
    w_init: Array,
    burn_in: int,
    retained: int,
    thin: int,
    step_size: float,
    seed: int,
) -> ChainResult:
    rng = np.random.default_rng(seed)
    w = np.asarray([project_spd(block) for block in w_init], dtype=float)
    phi, grad = posterior.phi_and_grad(w)

    accepted_burn = 0
    failed_burn = 0
    for _ in range(burn_in):
        w, phi, grad, accepted, failed = _cone_transition(
            posterior, w, phi, grad, step_size, rng
        )
        accepted_burn += int(accepted)
        failed_burn += int(failed)

    samples: List[Array] = []
    accepted = 0
    failed = 0
    n_transitions = retained * thin
    t0 = time.perf_counter()

    for k in range(n_transitions):
        w, phi, grad, was_accepted, was_failed = _cone_transition(
            posterior, w, phi, grad, step_size, rng
        )
        accepted += int(was_accepted)
        failed += int(was_failed)
        if (k + 1) % thin == 0:
            samples.append(w.copy())

    runtime = time.perf_counter() - t0
    return ChainResult(
        samples=np.asarray(samples),
        acceptance=float(accepted / max(n_transitions, 1)),
        burn_acceptance=float(accepted_burn / max(burn_in, 1)),
        numerical_failure_rate=float(failed / max(n_transitions, 1)),
        runtime_sec=float(runtime),
    )


def dispersed_initial_weights(
    posterior: GeneModulePosterior,
    chain_index: int,
    rng: np.random.Generator,
) -> Array:
    """Mildly overdispersed SPD initial states around the Wishart mode scale."""
    # Wishart mode is (nu-d-1) Psi when nu>d+1.  For nu=d+2 this is Psi.
    mode_scale = max(posterior.nu - posterior.d - 1.0, 1.0)
    base = mode_scale * posterior.psi
    global_scale = math.exp(0.22 * (chain_index - 0.5 * (3.0)))
    weights = []
    for _ in range(posterior.e_count):
        root, _ = spd_sqrt_and_inv_sqrt(base)
        tangent = 0.10 * sample_standard_symmetric(posterior.d, rng)
        weights.append(global_scale * sym(root @ sym_expm(tangent) @ root))
    return np.asarray(weights)


# =============================================================================
# Planted single-context data generation
# =============================================================================

def generate_planted_weights(
    rng: np.random.Generator,
    scale: float = 1.0,
) -> Array:
    """Known SPD truth with edge-specific anisotropy and a uniform eigenvalue floor."""
    out = np.empty((E, D, D), dtype=float)
    for e in range(E):
        a = rng.normal(size=(D, D))
        c = sym(a @ a.T / D)
        c *= D / max(np.trace(c), 1e-12)
        edge_scale = scale * (0.75 + 0.50 * rng.random())
        out[e] = project_spd(edge_scale * (0.35 * np.eye(D) + 0.65 * c))
    return out


def simulate_zero_mean_gaussian(
    weights_true: Array,
    n: int,
    rho: float,
    rng: np.random.Generator,
) -> Tuple[Array, Array, Array]:
    """Generate exactly from the stated zero-mean Gaussian precision model."""
    edge_ops = make_edge_operators(MODULE_EDGES, M, D)
    q_true = precision_from_weights(weights_true, edge_ops, rho)
    chol_q = np.linalg.cholesky(q_true)
    z = rng.standard_normal((n, P))
    # If Q=L L^T, x=L^{-T}z has covariance Q^{-1}.
    y = np.linalg.solve(chol_q.T, z.T).T
    s = sym(y.T @ y / n)
    return y, s, q_true


# =============================================================================
# Gradient audits
# =============================================================================

def _random_symmetric_direction(d: int, rng: np.random.Generator) -> Array:
    h = sample_standard_symmetric(d, rng)
    return h / max(np.linalg.norm(h, ord="fro"), 1e-12)


def directional_gradient_audit(
    posterior: GeneModulePosterior,
    weights: Array,
    seed: int = 101,
    eps: float = 1e-6,
) -> Dict[str, float]:
    """Check both Lebesgue score and intrinsic-potential gradient."""
    rng = np.random.default_rng(seed)
    evaluation = posterior.evaluate(weights)
    worst_score = 0.0
    worst_phi = 0.0

    for e in range(posterior.e_count):
        h = _random_symmetric_direction(posterior.d, rng)
        wp = weights.copy()
        wm = weights.copy()
        wp[e] = sym(weights[e] + eps * h)
        wm[e] = sym(weights[e] - eps * h)
        if not is_spd(wp[e]) or not is_spd(wm[e]):
            raise RuntimeError("gradient audit perturbation left SPD cone; reduce eps")

        ep = posterior.evaluate(wp)
        em = posterior.evaluate(wm)

        fd_score = (ep.log_target_lebesgue - em.log_target_lebesgue) / (2.0 * eps)
        an_score = float(np.sum(evaluation.score_lebesgue[e] * h))
        rel_score = abs(fd_score - an_score) / max(1.0, abs(fd_score), abs(an_score))
        worst_score = max(worst_score, rel_score)

        fd_phi = (ep.phi_intrinsic - em.phi_intrinsic) / (2.0 * eps)
        an_phi = float(np.sum(evaluation.grad_phi[e] * h))
        rel_phi = abs(fd_phi - an_phi) / max(1.0, abs(fd_phi), abs(an_phi))
        worst_phi = max(worst_phi, rel_phi)

    return {
        "max_relative_error_lebesgue_score": float(worst_score),
        "max_relative_error_intrinsic_gradient": float(worst_phi),
    }


# =============================================================================
# Diagnostics
# =============================================================================

def _split_chains(chains: Array) -> Array:
    chains = np.asarray(chains, dtype=float)
    if chains.ndim != 2:
        raise ValueError("chains must have shape (chain, draw)")
    m, n = chains.shape
    half = n // 2
    if half < 2:
        raise ValueError("too few draws for split diagnostics")
    return np.concatenate([chains[:, :half], chains[:, n - half :]], axis=0)


def _classic_rhat(chains: Array, eps: float = 1e-15) -> float:
    x = np.asarray(chains, dtype=float)
    m, n = x.shape
    chain_means = np.mean(x, axis=1)
    b = n * np.var(chain_means, ddof=1)
    w = np.mean(np.var(x, axis=1, ddof=1))
    if w < eps:
        return 1.0 if b < eps else float("inf")
    var_hat = (n - 1.0) / n * w + b / n
    return float(math.sqrt(max(var_hat / w, 0.0)))


def _rank_normalize(values: Array) -> Array:
    flat = np.asarray(values, dtype=float).reshape(-1)
    ranks = rankdata(flat, method="average")
    z = norm.ppf((ranks - 3.0 / 8.0) / (flat.size + 1.0 / 4.0))
    return z.reshape(np.asarray(values).shape)


def rank_normalized_split_rhat(chains: Array) -> float:
    split = _split_chains(chains)
    bulk = _classic_rhat(_rank_normalize(split))
    median = float(np.median(split))
    folded = np.abs(split - median)
    tail = _classic_rhat(_rank_normalize(folded))
    return float(max(bulk, tail))


def _autocorrelation_fft(x: Array, eps: float = 1e-15) -> Array:
    x = np.asarray(x, dtype=float)
    n = x.size
    centered = x - np.mean(x)
    variance_mass = float(np.dot(centered, centered))
    if variance_mass < eps:
        out = np.zeros(n)
        out[0] = 1.0
        return out
    fft = np.fft.rfft(np.concatenate([centered, np.zeros(n)]))
    acov = np.fft.irfft(fft * np.conjugate(fft), n=2 * n)[:n]
    return np.asarray(acov / acov[0], dtype=float)


def effective_sample_size(chains: Array) -> float:
    x = np.asarray(chains, dtype=float)
    z = _rank_normalize(x)
    m, n = z.shape
    rho = np.mean(np.stack([_autocorrelation_fft(z[c]) for c in range(m)]), axis=0)
    tau = 1.0
    for lag in range(1, n - 1, 2):
        pair = rho[lag] + rho[lag + 1]
        if not np.isfinite(pair) or pair < 0.0:
            break
        tau += 2.0 * pair
    tau = max(tau, 1.0)
    return float(min(m * n, max(1.0, m * n / tau)))


def scalar_traces(posterior: GeneModulePosterior, samples_by_chain: Array) -> Dict[str, Array]:
    c, s = samples_by_chain.shape[:2]
    logdet_q = np.empty((c, s))
    trace_q = np.empty((c, s))
    mean_trace_w = np.empty((c, s))
    first_edge_trace = np.empty((c, s))

    for ci in range(c):
        for si in range(s):
            w = samples_by_chain[ci, si]
            q = posterior.assemble_q(w)
            logdet_q[ci, si] = spd_logdet(q)
            trace_q[ci, si] = np.trace(q)
            edge_traces = np.trace(w, axis1=-2, axis2=-1)
            mean_trace_w[ci, si] = np.mean(edge_traces)
            first_edge_trace[ci, si] = edge_traces[0]

    return {
        "logdet_Q": logdet_q,
        "trace_Q": trace_q,
        "mean_trace_W": mean_trace_w,
        "first_edge_trace": first_edge_trace,
    }


def summarize_diagnostics(
    posterior: GeneModulePosterior,
    samples_by_chain: Array,
    chain_results: Sequence[ChainResult],
) -> pd.DataFrame:
    traces = scalar_traces(posterior, samples_by_chain)
    rows = []
    for name, values in traces.items():
        rows.append({
            "quantity": name,
            "rank_split_rhat": rank_normalized_split_rhat(values),
            "ess": effective_sample_size(values),
            "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)),
        })
    return pd.DataFrame(rows)


# =============================================================================
# Posterior summaries for the planted single-context sanity check
# =============================================================================

def posterior_edge_summary(
    pooled_samples: Array,
    w_true: Array,
    level: float,
) -> pd.DataFrame:
    alpha = 0.5 * (1.0 - level)
    rows = []
    mean_w = np.mean(pooled_samples, axis=0)

    for e, (i, j) in enumerate(MODULE_EDGES):
        traces = np.trace(pooled_samples[:, e], axis1=-2, axis2=-1)
        true_trace = float(np.trace(w_true[e]))
        lo, hi = np.quantile(traces, [alpha, 1.0 - alpha])
        rows.append({
            "edge_index": e,
            "edge": f"{MODULE_NAMES[i]}--{MODULE_NAMES[j]}",
            "trace_true": true_trace,
            "trace_post_mean": float(np.mean(traces)),
            "trace_ci_low": float(lo),
            "trace_ci_high": float(hi),
            "trace_truth_covered": bool(lo <= true_trace <= hi),
            "airm_distance_posterior_mean_to_truth": airm_distance(mean_w[e], w_true[e]),
        })
    return pd.DataFrame(rows)


def entry_coverage(pooled_samples: Array, w_true: Array, level: float) -> Dict[str, float]:
    alpha = 0.5 * (1.0 - level)
    iu = np.triu_indices(D)
    draws = pooled_samples[:, :, iu[0], iu[1]]
    truth = w_true[:, iu[0], iu[1]]
    lo = np.quantile(draws, alpha, axis=0)
    hi = np.quantile(draws, 1.0 - alpha, axis=0)
    covered = (truth >= lo) & (truth <= hi)
    return {
        "entry_credible_level": float(level),
        "entry_coverage": float(np.mean(covered)),
        "entry_interval_width_mean": float(np.mean(hi - lo)),
    }


# =============================================================================
# End-to-end single-context run
# =============================================================================

def run_single_context(cfg: GeneModuleConfig) -> Dict[str, object]:
    cfg.validate()
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(cfg.data_seed)
    w_true = generate_planted_weights(rng, scale=cfg.truth_scale)
    y, s, q_true = simulate_zero_mean_gaussian(
        w_true, n=cfg.n_obs, rho=cfg.rho, rng=rng
    )

    posterior = GeneModulePosterior(
        y=y,
        edges=MODULE_EDGES,
        m=M,
        d=D,
        rho=cfg.rho,
        nu=cfg.nu,
        psi=cfg.psi,
    )

    grad_audit = directional_gradient_audit(posterior, w_true)

    chain_results: List[ChainResult] = []
    for c in range(cfg.n_chains):
        init_rng = np.random.default_rng(cfg.chain_seed + 10_000 + c)
        w_init = dispersed_initial_weights(posterior, c, init_rng)
        result = run_conemala_chain(
            posterior=posterior,
            w_init=w_init,
            burn_in=cfg.burn_in,
            retained=cfg.retained,
            thin=cfg.thin,
            step_size=cfg.step_size,
            seed=cfg.chain_seed + c,
        )
        chain_results.append(result)
        print(
            f"chain {c+1}/{cfg.n_chains}: "
            f"burn_acc={result.burn_acceptance:.3f} "
            f"prod_acc={result.acceptance:.3f} "
            f"fail={result.numerical_failure_rate:.4f} "
            f"time={result.runtime_sec:.2f}s"
        )

    samples_by_chain = np.stack([r.samples for r in chain_results], axis=0)
    pooled = samples_by_chain.reshape(-1, E, D, D)

    diag_df = summarize_diagnostics(posterior, samples_by_chain, chain_results)
    edge_df = posterior_edge_summary(pooled, w_true, cfg.credible_level)
    coverage = entry_coverage(pooled, w_true, cfg.credible_level)

    q_eigs = np.linalg.eigvalsh(q_true)
    sigma_true = spd_inverse(q_true)
    rel_s_error = float(np.linalg.norm(s - sigma_true) / np.linalg.norm(sigma_true))

    summary = {
        "experiment": "gene_module_single_context_core_check",
        "status": "corrected_core_not_experiment_A",
        "model": {
            "m": M,
            "d": D,
            "p": P,
            "edges": [list(e) for e in MODULE_EDGES],
            "module_names": list(MODULE_NAMES),
            "genes": list(GENES),
            "n_obs": cfg.n_obs,
            "rho": cfg.rho,
            "wishart_nu": cfg.nu,
            "wishart_psi_scale": cfg.psi_scale,
            "prior_family": "Wishart relative to Lebesgue measure",
        },
        "sampler": {
            "kernel": "exact product-AIRM ConeMALA",
            "step_size": cfg.step_size,
            "n_chains": cfg.n_chains,
            "burn_in_transitions_per_chain": cfg.burn_in,
            "retained_draws_per_chain": cfg.retained,
            "thin": cfg.thin,
            "production_acceptance_by_chain": [r.acceptance for r in chain_results],
            "burn_acceptance_by_chain": [r.burn_acceptance for r in chain_results],
            "numerical_failure_rate_by_chain": [r.numerical_failure_rate for r in chain_results],
        },
        "gradient_audit": grad_audit,
        "truth": {
            "q_condition_number": float(q_eigs[-1] / q_eigs[0]),
            "q_min_eigenvalue": float(q_eigs[0]),
            "relative_sample_covariance_error": rel_s_error,
        },
        "coverage": coverage,
        "max_rank_split_rhat": float(diag_df["rank_split_rhat"].max()),
        "min_ess": float(diag_df["ess"].min()),
    }

    diag_df.to_csv(out / "sampler_diagnostics.csv", index=False)
    edge_df.to_csv(out / "posterior_edge_summary.csv", index=False)
    np.savez_compressed(
        out / "ground_truth_and_data.npz",
        W_true=w_true,
        Q_true=q_true,
        Y=y,
        S=s,
        edges=np.asarray(MODULE_EDGES, dtype=int),
        modules=np.asarray(MODULE_NAMES),
        genes=np.asarray(GENES),
    )
    if cfg.save_samples:
        np.savez_compressed(
            out / "posterior_samples.npz",
            samples_by_chain=samples_by_chain,
            acceptance=np.asarray([r.acceptance for r in chain_results]),
            burn_acceptance=np.asarray([r.burn_acceptance for r in chain_results]),
            step_size=cfg.step_size,
        )

    with open(out / "run_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    with open(out / "run_config.json", "w", encoding="utf-8") as handle:
        config_json = asdict(cfg)
        json.dump(config_json, handle, indent=2)

    print("\nCorrected gene-module core summary")
    print("----------------------------------")
    print(json.dumps(summary, indent=2))
    print(f"\nOutputs: {out.resolve()}")

    return {
        "posterior": posterior,
        "samples_by_chain": samples_by_chain,
        "summary": summary,
        "diagnostics": diag_df,
        "edge_summary": edge_df,
    }


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Corrected single-context gene-module ConeMALA core."
    )
    parser.add_argument("--profile", choices=("smoke", "pilot", "paper"), default="smoke")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--n-obs", type=int, default=None)
    parser.add_argument("--rho", type=float, default=None)
    parser.add_argument("--nu", type=float, default=None)
    parser.add_argument("--psi-scale", type=float, default=None)
    parser.add_argument("--step-size", type=float, default=None)
    parser.add_argument("--n-chains", type=int, default=None)
    parser.add_argument("--burn-in", type=int, default=None)
    parser.add_argument("--retained", type=int, default=None)
    parser.add_argument("--thin", type=int, default=None)
    parser.add_argument("--data-seed", type=int, default=None)
    parser.add_argument("--chain-seed", type=int, default=None)
    parser.add_argument("--no-save-samples", action="store_true")
    return parser.parse_args()


def apply_overrides(cfg: GeneModuleConfig, args: argparse.Namespace) -> GeneModuleConfig:
    data = asdict(cfg)
    mapping = {
        "output_dir": args.output_dir,
        "n_obs": args.n_obs,
        "rho": args.rho,
        "nu": args.nu,
        "psi_scale": args.psi_scale,
        "step_size": args.step_size,
        "n_chains": args.n_chains,
        "burn_in": args.burn_in,
        "retained": args.retained,
        "thin": args.thin,
        "data_seed": args.data_seed,
        "chain_seed": args.chain_seed,
    }
    for key, value in mapping.items():
        if value is not None:
            data[key] = value
    if args.no_save_samples:
        data["save_samples"] = False
    new_cfg = GeneModuleConfig(**data)
    new_cfg.validate()
    return new_cfg


def main() -> None:
    args = parse_args()
    cfg = make_config(args.profile, args.output_dir)
    cfg = apply_overrides(cfg, args)
    run_single_context(cfg)


if __name__ == "__main__":
    main()
