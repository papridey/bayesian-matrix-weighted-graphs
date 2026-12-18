#!/usr/bin/env python3
"""BMWG under model misspecification: a simulation check of Proposition 3.

Place this file next to gene_module_conemala_core.py, run_bmwg_map_ablation.py
and run_bmwg_scalability.py, and run it there. It reuses, unchanged:
  * GeneModulePosterior and the exact-MH ConeMALA kernel (core),
  * the log-Cholesky MAP objective with analytic gradients (MAP ablation),
  * the cycle graph, planted SPD truth, warmed-state step tuning, prior-mean
    initialization and diagnostic gates (scalability driver).

What is checked (Proposition 3)
-------------------------------
Let Sigma0 be the covariance of the data and
    F(W) = tr(Sigma0 Q(W)) - log det Q(W),   Q(W) = rho I + sum_e B_e W_e B_e^T.
(a) W_dagger = argmin F over the CLOSED cone is computed from Sigma0 alone and
    certified by the convex KKT conditions
        G_e = B_e^T (Sigma0 - Q(W)^{-1}) B_e  >= 0,   W_e >= 0,   tr(G_e W_e) = 0.
(b) MAP -> W_dagger, and its sampling covariance is the sandwich
    I^{-1} J I^{-1} / n, not I^{-1} / n. Checked by Monte Carlo over replicates
    (variance ratios) and by 90% Wald-interval coverage of W_dagger.
(c) The posterior concentrates at W_dagger with covariance I(W_dagger)^{-1}/n.
    Checked by posterior-variance ratios and 90% credible-interval coverage.
For a boundary target (repulsive block), (b)-(c) do not apply; we instead
report lambda_min(W_e) for the MAP and the posterior as n grows.

Scenarios (each run at every sample size)
-----------------------------------------
  S0_correct          Gaussian data from BMWG (control: everything calibrated)
  S1_t10, S1_t5       multivariate t (df 10 / 5) with the S0 covariance;
                      W_dagger = W_star but J != I (mild / severe)
  S2_rep_mild/severe  one edge block repulsive along one direction
                      (Q_ij has a positive eigenvalue); Gaussian data
  S3_edge_mild/severe true graph has an extra chord the scaffold omits

Examples
--------
  python3 run_bmwg_misspecification.py --profile smoke
  python3 run_bmwg_misspecification.py --profile pilot
  python3 run_bmwg_misspecification.py --profile paper

Nothing here tunes on the truth; the truth is used only to score results.
Dependencies: numpy, scipy, pandas, threadpoolctl; matplotlib (optional, figure).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize
from scipy.stats import norm

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    threadpool_limits = None

import gene_module_conemala_core as core
import run_bmwg_scalability as rbs
from run_bmwg_map_ablation import objective as map_objective
from run_bmwg_map_ablation import pack as map_pack
from run_bmwg_map_ablation import unpack as map_unpack
from run_bmwg_scalability import (cycle_edges, planted_weights, run_context,
                                  stable_rng)

VERSION = "BMWG-misspecification-v1.3"

PROFILES = {
    # Code check only; never report.
    "smoke": dict(sizes=[250, 1000], map_reps=6, post_sizes=[1000], post_reps=2,
                  post_scenarios=["S0_correct", "S1_t5", "S2_rep_severe"],
                  chains=2, burn_in=150, retained=200, thin=1,
                  pilot_burn=100, pilot_retained=60),
    "pilot": dict(sizes=[250, 500, 1000, 2000], map_reps=50, post_sizes=[500, 2000],
                  post_reps=8, post_scenarios=["S0_correct", "S1_t5", "S2_rep_severe",
                                               "S3_edge_severe"],
                  chains=4, burn_in=800, retained=800, thin=2,
                  pilot_burn=300, pilot_retained=150),
    "paper": dict(sizes=[250, 500, 1000, 2000], map_reps=200, post_sizes=[500, 2000],
                  post_reps=30, post_scenarios=["S0_correct", "S1_t5", "S2_rep_severe",
                                                "S3_edge_severe"],
                  chains=4, burn_in=2000, retained=2000, thin=2,
                  pilot_burn=600, pilot_retained=200),
}
ALL_SCENARIOS = ["S0_correct", "S1_t10", "S1_t5", "S2_rep_mild", "S2_rep_severe",
                 "S3_edge_mild", "S3_edge_severe"]
Z90 = float(norm.ppf(0.95))


# =============================================================================
# Scenario construction (population level)
# =============================================================================

def make_truth(args) -> Dict[str, object]:
    m, d, rho = args.m, args.d, args.rho
    edges = cycle_edges(m, "cycle")
    ops = core.make_edge_operators(edges, m, d)
    w_star = planted_weights(len(edges), d, stable_rng(args.truth_seed, m, d, 81001))
    return dict(edges=edges, ops=ops, w_star=w_star, rho=rho, m=m, d=d)


def scenario_population(name: str, truth: Dict[str, object]) -> Dict[str, object]:
    """Return the data-generating precision Q0 and noise law of a scenario."""
    m, d, rho = truth["m"], truth["d"], truth["rho"]
    edges, ops, w_star = truth["edges"], truth["ops"], truth["w_star"]
    q_model = core.precision_from_weights(w_star, ops, rho)
    info: Dict[str, object] = {"noise": "gaussian", "df": None, "target_edge": 0}

    if name == "S0_correct":
        q0 = q_model
    elif name in ("S1_t10", "S1_t5"):
        q0 = q_model
        info.update(noise="t", df=10.0 if name == "S1_t10" else 5.0)
    elif name in ("S2_rep_mild", "S2_rep_severe"):
        # Replace W_e on edge 0 by A_e = W_e - (lambda_u + a) u u^T, where u is
        # the top eigenvector of W_e; A_e has eigenvalue -a along u, so the true
        # off-diagonal block Q_ij = -A_e is repulsive (positive) along u.
        a = 0.10 if name == "S2_rep_mild" else 0.30
        e = 0
        vals, vecs = np.linalg.eigh(w_star[e])
        u = vecs[:, -1]
        a_e = core.sym(w_star[e] - (vals[-1] + a) * np.outer(u, u))
        q0 = q_model + ops[e] @ (a_e - w_star[e]) @ ops[e].T
        info.update(repulsive_strength=a, repulsive_direction=u.tolist())
    elif name in ("S3_edge_mild", "S3_edge_severe"):
        # The truth contains the chord (0, 2), which the cycle scaffold omits.
        scale = 0.3 if name == "S3_edge_mild" else 1.0
        extra = core.make_edge_operators(((0, 2),), m, d)[0]
        w_extra = scale * planted_weights(1, d, stable_rng(4242, m, d, 81002))[0]
        q0 = q_model + extra @ w_extra @ extra.T
        info.update(extra_edge=[0, 2], extra_edge_scale=scale)
    else:
        raise ValueError(name)

    q0 = core.sym(q0)
    eig = np.linalg.eigvalsh(q0)
    if eig[0] <= 1e-6:
        raise AssertionError(f"{name}: data precision is not positive definite")
    info.update(q0=q0, sigma0=core.spd_inverse(q0), q0_min_eig=float(eig[0]))
    return info


# =============================================================================
# (a) KL projection onto the closed cone, with a KKT certificate
# =============================================================================

def _chol_unpack(x: np.ndarray, q: int, d: int) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Plain Cholesky factors (diagonal may reach 0), so the boundary is reachable."""
    x = x.reshape(q, d * (d + 1) // 2)
    w = np.empty((q, d, d)); ls = []
    for e in range(q):
        L = np.zeros((d, d)); k = 0
        for i in range(d):
            for j in range(i + 1):
                L[i, j] = x[e, k]; k += 1
        ls.append(L); w[e] = L @ L.T
    return w, ls


def _chol_pack(w: np.ndarray) -> np.ndarray:
    out = []
    for x in w:
        L = np.linalg.cholesky(core.project_spd(x, 1e-6))
        for i in range(L.shape[0]):
            for j in range(i + 1):
                out.append(L[i, j])
    return np.asarray(out)


def kl_gradients(w, sigma0, ops, rho):
    q = core.precision_from_weights(w, ops, rho)
    qinv = core.spd_inverse(q)
    f = float(np.sum(sigma0 * q) - core.spd_logdet(q))
    g = np.stack([core.sym(b.T @ (sigma0 - qinv) @ b) for b in ops])
    return f, g


def kl_projection(sigma0, truth, w_init) -> Tuple[np.ndarray, Dict[str, float]]:
    ops, rho = truth["ops"], truth["rho"]
    qn, d = len(ops), truth["d"]

    def fun(x):
        w, ls = _chol_unpack(x, qn, d)
        f, g = kl_gradients(w, sigma0, ops, rho)
        grad = []
        for e, L in enumerate(ls):
            gl = 2.0 * g[e] @ L
            for i in range(d):
                for j in range(i + 1):
                    grad.append(gl[i, j])
        return f, np.asarray(grad)

    best = None
    for start in (w_init, np.repeat(np.eye(d)[None], qn, axis=0)):
        r = minimize(fun, _chol_pack(start), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=20000, ftol=1e-15, gtol=1e-12, maxcor=30))
        if best is None or r.fun < best.fun:
            best = r
    w, _ = _chol_unpack(best.x, qn, d)
    w = np.stack([core.sym(x) for x in w])
    _, g = kl_gradients(w, sigma0, ops, rho)
    # KKT for min F over the PSD cone: G_e >= 0, W_e >= 0, <G_e, W_e> = 0.
    cert = {
        "objective": float(best.fun),
        "optimizer_success": bool(best.success),
        "kkt_min_eig_gradient": float(min(np.linalg.eigvalsh(x)[0] for x in g)),
        "kkt_complementarity": float(max(abs(np.sum(g[e] * w[e])) for e in range(qn))),
        "kkt_min_eig_W": float(min(np.linalg.eigvalsh(x)[0] for x in w)),
    }
    scale = max(1.0, float(np.max(np.abs(sigma0))))
    cert["kkt_certified"] = bool(cert["kkt_min_eig_gradient"] > -1e-5 * scale
                                 and cert["kkt_complementarity"] < 1e-5 * scale
                                 and cert["kkt_min_eig_W"] > -1e-8)
    return w, cert


# =============================================================================
# Data, MAP, Fisher information and sandwich
# =============================================================================

def simulate(pop, n, rng) -> np.ndarray:
    l = np.linalg.cholesky(pop["sigma0"])
    x = rng.standard_normal((n, l.shape[0])) @ l.T          # N(0, Sigma0)
    if pop["noise"] == "t":
        df = float(pop["df"])
        g = rng.chisquare(df, size=n) / df
        x = x / np.sqrt(g)[:, None] * np.sqrt((df - 2.0) / df)  # covariance Sigma0
    return x


def make_posterior(y, truth, nu):
    return core.GeneModulePosterior(y, edges=truth["edges"], m=truth["m"], d=truth["d"],
                                    rho=truth["rho"], nu=nu, psi=np.eye(truth["d"]) / nu)


def fit_map(post, starts, seed, grad_tol, maxiter) -> Tuple[np.ndarray, Dict[str, object]]:
    """Lebesgue MAP via the MAP-ablation objective (log-Cholesky, no Jacobian)."""
    rng = np.random.default_rng(seed)
    inits = [np.repeat(np.eye(post.d)[None], post.e_count, axis=0)]
    for _ in range(starts - 1):
        inits.append(np.stack([core.project_spd(np.eye(post.d) + 0.25 * rng.normal(size=(post.d, post.d)))
                               for _ in range(post.e_count)]))
    best = None
    for w0 in inits:
        r = minimize(map_objective, map_pack(w0), args=(post,), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=maxiter, ftol=1e-14, gtol=grad_tol / 100, maxls=60, maxcor=20))
        f, g = map_objective(r.x, post)
        rec = dict(x=r.x, fun=float(f), grad_inf=float(np.max(np.abs(g))), success=bool(r.success))
        if best is None or rec["fun"] < best["fun"] - 1e-9:
            best = rec
    w, _ = map_unpack(best["x"], post.d, post.e_count)
    passed = bool(best["grad_inf"] < grad_tol and best["fun"] < 1e70)
    return w, dict(map_grad_inf=best["grad_inf"], map_pass=passed)


def svec_all(w: np.ndarray) -> np.ndarray:
    return np.concatenate([core.svec(x) for x in w])


def fisher_matrix(w, truth) -> np.ndarray:
    """I(W)[a,b] = 1/2 tr(Q^-1 L(E_a) Q^-1 L(E_b)) in svec coordinates."""
    ops, d = truth["ops"], truth["d"]
    q = core.precision_from_weights(w, ops, truth["rho"])
    qinv = core.spd_inverse(q)
    k = d * (d + 1) // 2
    z = []
    for b in ops:
        for idx in range(k):
            unit = np.zeros(k); unit[idx] = 1.0
            z.append(qinv @ (b @ core.smat(unit, d) @ b.T))
    z = np.asarray(z)
    return 0.5 * np.einsum("aij,bji->ab", z, z)


def score_covariance(w, y, truth) -> np.ndarray:
    """Empirical covariance J of per-observation scores of 1/2{y'Qy - logdet Q}."""
    ops, d = truth["ops"], truth["d"]
    iu = np.triu_indices(d)
    wgt = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    cols = []
    for b in ops:
        delta = y @ b                                   # rows: B_e^T y_r
        outer = delta[:, iu[0]] * delta[:, iu[1]]       # upper entries of delta delta^T
        cols.append(0.5 * outer * wgt)                  # svec(1/2 delta delta^T)
    s = np.concatenate(cols, axis=1)                    # constant part cancels in cov
    return np.cov(s, rowvar=False, bias=True)


def edge_lambda_min(w, e) -> float:
    return float(np.linalg.eigvalsh(core.sym(w[e]))[0])


# =============================================================================
# Drivers
# =============================================================================

def map_replicate(scn, pop, w_dag, interior, truth, n, rep, args):
    rng = stable_rng(args.data_seed, 91000 + ALL_SCENARIOS.index(scn), n, rep)
    y = simulate(pop, n, rng)
    post = make_posterior(y, truth, args.nu)
    w_map, info = fit_map(post, args.map_starts, int(rng.integers(1 << 30)), args.grad_tol, args.maxiter)
    row = dict(scenario=scn, n=n, rep=rep, **info,
               frob_to_target=float(np.linalg.norm(w_map - w_dag)),
               lambda_min_target_edge=edge_lambda_min(w_map, pop["target_edge"]))
    theta, theta_dag = svec_all(w_map), svec_all(w_dag)
    row["_theta"] = theta
    if interior:
        i_hat = fisher_matrix(w_map, truth)
        i_inv = np.linalg.inv(i_hat)
        sand = i_inv @ score_covariance(w_map, y, truth) @ i_inv
        se_f = np.sqrt(np.diag(i_inv) / n); se_s = np.sqrt(np.diag(sand) / n)
        err = np.abs(theta - theta_dag)
        row.update(cover90_fisher=float(np.mean(err <= Z90 * se_f)),
                   cover90_sandwich=float(np.mean(err <= Z90 * se_s)),
                   _sand_diag=np.diag(sand))
    return row


def map_centered_initial(w_map: np.ndarray):
    """Overdispersed chain starts around the data's own MAP (never the truth).

    The scalability driver starts chains near the Wishart prior mean I_d. When
    the KL target lies on the boundary of the cone (repulsive block), the
    posterior concentrates near lambda_min(W_e) = O(1/n), and chains started at
    I_d with a step size tuned elsewhere can fail to move. Starting from the
    MAP, a data-only quantity, avoids this; the dispersion (AIRM tangent noise
    0.10 per edge, global scale exp(0.05 (c - 1.5))) keeps R-hat meaningful.
    The ConeMALA kernel and the tuning procedure are unchanged.
    """
    def initial(posterior, chain, seed):
        rng = stable_rng(seed, 9911, chain)
        scale = np.exp(0.05 * (chain - 1.5))
        out = []
        for e in range(posterior.e_count):
            root, _ = core.spd_sqrt_and_inv_sqrt(core.project_spd(w_map[e], 1e-10))
            tangent = 0.10 * core.sample_standard_symmetric(posterior.d, rng)
            out.append(scale * core.sym(root @ core.sym_expm(tangent) @ root))
        return np.asarray(out)
    return initial


def posterior_replicate(scn, pop, w_dag, interior, truth, n, rep, args, i_inv_dag):
    rng = stable_rng(args.data_seed, 92000 + ALL_SCENARIOS.index(scn), n, rep)
    y = simulate(pop, n, rng)
    post_for_map = make_posterior(y, truth, args.nu)
    w_map, _ = fit_map(post_for_map, args.map_starts, int(rng.integers(1 << 30)),
                       args.grad_tol, args.maxiter)
    rbs.fit_initial = map_centered_initial(w_map)   # used by run_context and tune_step
    ns = argparse.Namespace(no_tune=False, step_size=args.step_size_at_500 * 500.0 / n,
                            pilot_burn=args.pilot_burn, pilot_retained=args.pilot_retained,
                            chains=args.chains, burn_in=args.burn_in, retained=args.retained,
                            thin=args.thin * (1 if interior else args.boundary_thin_mult),
                            max_rhat=args.max_rhat, min_ess=args.min_ess)
    fit = run_context(y, truth["edges"], truth["m"], truth["d"], truth["rho"], args.nu, ns,
                      chain_seed=int(rng.integers(1 << 30)), edge_index=pop["target_edge"])
    st = fit["statistics"]
    draws = fit["samples"].reshape(-1, len(truth["edges"]), truth["d"], truth["d"])
    lam = np.array([edge_lambda_min(x, pop["target_edge"]) for x in draws])
    if interior:
        gate, gate_type = bool(st["extended_gate_pass"]), "extended"
    else:
        # Boundary target: the repulsive edge's off-diagonal entry mixes slowly
        # near the cone boundary. Gate on the main diagnostics plus R-hat of the
        # edge entries; their ESS is recorded (min_edge_ess) and must be disclosed.
        gate = bool(st["basic_gate_pass"] and st["max_extra_split_rhat"] <= args.max_rhat)
        gate_type = "basic+edge_rhat"
    row = dict(scenario=scn, n=n, rep=rep, gate_pass=gate, gate_type=gate_type,
               max_split_rhat=st["max_split_rhat"], min_ess=st["min_ess"],
               max_edge_rhat=st["max_extra_split_rhat"], min_edge_ess=st["min_extra_ess"],
               step_size=st["step_size"], acceptance=st["acceptance_mean"],
               frob_postmean_to_target=float(np.linalg.norm(fit["mean_w"] - w_dag)),
               lambda_min_target_edge_post_median=float(np.median(lam)),
               lambda_min_target_edge_post_q95=float(np.quantile(lam, 0.95)))
    if interior:
        th = np.stack([svec_all(x) for x in draws])
        lo, hi = np.quantile(th, [0.05, 0.95], axis=0)
        t_dag = svec_all(w_dag)
        post_var = th.var(axis=0, ddof=1)
        row.update(cover90_credible=float(np.mean((t_dag >= lo) & (t_dag <= hi))),
                   postvar_over_fisher=float(np.mean(post_var / (np.diag(i_inv_dag) / n))))
        row["_post_var"] = post_var
    return row


def summarize(map_df, post_df, targets, out: Path):
    rows = []
    for (scn, n), g in map_df.groupby(["scenario", "n"]):
        tgt = targets[scn]
        r = dict(scenario=scn, n=n, reps=len(g), map_pass=int(g.map_pass.sum()),
                 interior_target=tgt["interior"],
                 lambda_min_target_dagger=tgt["lambda_min_target_edge"],
                 mean_frob_map_to_target=g.frob_to_target.mean(),
                 sqrt_n_mean_frob=np.sqrt(n) * g.frob_to_target.mean(),
                 mean_lambda_min_map_target_edge=g.lambda_min_target_edge.mean())
        if tgt["interior"] and "cover90_fisher" in g:
            gp = g[g.map_pass]
            r.update(cover90_wald_fisher=gp.cover90_fisher.mean(),
                     cover90_wald_sandwich=gp.cover90_sandwich.mean())
            theta = np.stack(gp["_theta"].to_numpy())
            mc_var = n * theta.var(axis=0, ddof=1)               # n * MC variance of MAP
            fisher_diag = np.diag(tgt["_i_inv"])
            sand_mean = np.mean(np.stack(gp["_sand_diag"].to_numpy()), axis=0)
            r.update(mc_var_over_fisher=float(np.mean(mc_var / fisher_diag)),
                     mc_var_over_sandwich=float(np.mean(mc_var / sand_mean)))
        rows.append(r)
    map_sum = pd.DataFrame(rows)
    map_sum.to_csv(out / "summary_map.csv", index=False)

    post_sum = pd.DataFrame()
    if post_df is not None and not post_df.empty:
        prow = []
        for (scn, n), g in post_df.groupby(["scenario", "n"]):
            gp = g[g.gate_pass]
            r = dict(scenario=scn, n=n, fits=len(g), gates_passed=len(gp),
                     gate_type=g.gate_type.iloc[0], min_edge_ess=float(gp.min_edge_ess.min()) if len(gp) else np.nan,
                     mean_frob_postmean_to_target=gp.frob_postmean_to_target.mean(),
                     lambda_min_post_median=gp.lambda_min_target_edge_post_median.mean())
            if "cover90_credible" in gp and gp.cover90_credible.notna().any():
                r.update(cover90_credible=gp.cover90_credible.mean(),
                         postvar_over_fisher=gp.postvar_over_fisher.mean())
                sub = map_sum[(map_sum.scenario == scn) & (map_sum.n == n)]
                if len(sub) and "mc_var_over_fisher" in sub:
                    # Posterior variance vs. the actual MAP sampling variance.
                    r["postvar_over_mc_var"] = float(r["postvar_over_fisher"] /
                                                     sub.mc_var_over_fisher.iloc[0])
            prow.append(r)
        post_sum = pd.DataFrame(prow)
        post_sum.to_csv(out / "summary_posterior.csv", index=False)
    return map_sum, post_sum


def plot_boundary(map_df, post_df, out: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[info] matplotlib unavailable; skipping figure")
        return
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for scn, mk in (("S0_correct", "o"), ("S2_rep_mild", "s"), ("S2_rep_severe", "^")):
        g = map_df[map_df.scenario == scn].groupby("n").lambda_min_target_edge.mean()
        if len(g):
            ax.plot(g.index, g.values, marker=mk, label=f"MAP, {scn}")
    if post_df is not None and not post_df.empty:
        g = post_df[(post_df.scenario == "S2_rep_severe") & post_df.gate_pass]
        g = g.groupby("n").lambda_min_target_edge_post_median.mean()
        if len(g):
            ax.plot(g.index, g.values, marker="x", ls="--", label="posterior median, S2_rep_severe")
    ax.set_xscale("log"); ax.set_xlabel("n"); ax.set_ylabel(r"$\lambda_{\min}(W_e)$, repulsive edge")
    ax.legend(fontsize=6); fig.tight_layout()
    fig.savefig(out / "lambda_min_repulsive_edge.pdf"); fig.savefig(out / "lambda_min_repulsive_edge.png", dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", choices=PROFILES, default="smoke")
    p.add_argument("--scenarios", default=",".join(ALL_SCENARIOS))
    p.add_argument("--m", type=int, default=5)
    p.add_argument("--d", type=int, default=3)
    p.add_argument("--rho", type=float, default=0.5)
    p.add_argument("--nu", type=float, default=None, help="Wishart dof (default d+2, as in the paper)")
    p.add_argument("--truth-seed", type=int, default=11)
    p.add_argument("--data-seed", type=int, default=2027)
    p.add_argument("--map-starts", type=int, default=2)
    p.add_argument("--maxiter", type=int, default=3000)
    p.add_argument("--grad-tol", type=float, default=1e-3)
    p.add_argument("--step-size-at-500", type=float, default=0.0032)
    p.add_argument("--max-rhat", type=float, default=1.05)
    p.add_argument("--min-ess", type=float, default=400)
    p.add_argument("--boundary-thin-mult", type=int, default=1,
                   help="Extra thinning for boundary-target scenarios (slow-mixing edge)")
    p.add_argument("--skip-posterior", action="store_true")
    p.add_argument("--output-dir", default="results_rebuttal/misspecification")
    args = p.parse_args()
    for k, v in PROFILES[args.profile].items():
        setattr(args, k, v)
    if args.nu is None:
        args.nu = args.d + 2.0
    if args.profile == "smoke":
        args.min_ess = 20  # smoke budgets cannot meet the paper gate
    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    out = Path(args.output_dir) / args.profile
    out.mkdir(parents=True, exist_ok=True)

    truth = make_truth(args)
    targets: Dict[str, Dict[str, object]] = {}
    pops = {}
    print(f"[info] {VERSION}: cycle m={args.m} d={args.d} rho={args.rho} nu={args.nu}")
    for scn in scenarios:
        pop = scenario_population(scn, truth)
        w_dag, cert = kl_projection(pop["sigma0"], truth, truth["w_star"])
        lam = [edge_lambda_min(w_dag, e) for e in range(len(truth["edges"]))]
        interior = bool(min(lam) > 1e-3)
        targets[scn] = dict(cert, interior=interior, lambda_min_by_edge=lam,
                            lambda_min_target_edge=lam[pop["target_edge"]],
                            frob_dagger_minus_star=float(np.linalg.norm(w_dag - truth["w_star"])),
                            q0_min_eig=pop["q0_min_eig"], noise=pop["noise"], df=pop["df"],
                            _w_dag=w_dag,
                            _i_inv=np.linalg.inv(fisher_matrix(w_dag, truth)) if interior else None)
        pops[scn] = pop
        print(f"  [target] {scn}: KKT certified={cert['kkt_certified']} interior={interior} "
              f"lambda_min(target edge)={lam[pop['target_edge']]:.4f} "
              f"|W_dag - W_star|={targets[scn]['frob_dagger_minus_star']:.4f}")
        if not cert["kkt_certified"]:
            raise RuntimeError(f"KL projection for {scn} failed its KKT certificate: {cert}")

    public_targets = {k: {a: b for a, b in v.items() if not a.startswith("_")} for k, v in targets.items()}
    (out / "population_targets.json").write_text(json.dumps(public_targets, indent=2))
    np.savez_compressed(out / "targets.npz", W_star=truth["w_star"], edges=np.asarray(truth["edges"]),
                        **{f"W_dagger_{k}": v["_w_dag"] for k, v in targets.items()})

    ctx = threadpool_limits(limits=1) if threadpool_limits else None
    if ctx: ctx.__enter__()
    t0 = time.perf_counter()
    map_rows = []
    for scn in scenarios:
        for n in args.sizes:
            for rep in range(args.map_reps):
                map_rows.append(map_replicate(scn, pops[scn], targets[scn]["_w_dag"],
                                              targets[scn]["interior"], truth, n, rep, args))
            g = [r for r in map_rows if r["scenario"] == scn and r["n"] == n]
            msg = f"  [MAP] {scn} n={n}: pass={sum(r['map_pass'] for r in g)}/{len(g)} " \
                  f"mean|MAP-W_dag|={np.mean([r['frob_to_target'] for r in g]):.4f}"
            if targets[scn]["interior"]:
                msg += (f" cover90 fisher={np.mean([r['cover90_fisher'] for r in g]):.3f}"
                        f" sandwich={np.mean([r['cover90_sandwich'] for r in g]):.3f}")
            else:
                msg += f" lambda_min(MAP)={np.mean([r['lambda_min_target_edge'] for r in g]):.4f}"
            print(msg, flush=True)
    map_df = pd.DataFrame(map_rows)
    map_df.drop(columns=[c for c in map_df.columns if c.startswith("_")]).to_csv(out / "map_replicates.csv", index=False)

    post_df = None
    if not args.skip_posterior:
        post_rows = []
        for scn in [s for s in args.post_scenarios if s in scenarios]:
            for n in args.post_sizes:
                for rep in range(args.post_reps):
                    print(f"  [posterior] {scn} n={n} rep={rep}", flush=True)
                    post_rows.append(posterior_replicate(scn, pops[scn], targets[scn]["_w_dag"],
                                                         targets[scn]["interior"], truth, n, rep, args,
                                                         targets[scn]["_i_inv"]))
        post_df = pd.DataFrame(post_rows)
        post_df.drop(columns=[c for c in post_df.columns if c.startswith("_")]).to_csv(
            out / "posterior_replicates.csv", index=False)
    if ctx: ctx.__exit__(None, None, None)

    map_sum, post_sum = summarize(map_df, post_df, targets, out)
    plot_boundary(map_df, post_df, out)
    meta = dict(version=VERSION, args={k: v for k, v in vars(args).items()},
                elapsed_sec=time.perf_counter() - t0, python=sys.version.split()[0],
                platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
                core_sha256=hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest())
    (out / "run_config.json").write_text(json.dumps(meta, indent=2, default=str))
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
    print("\nMAP summary\n", map_sum.round(4).to_string(index=False))
    if not post_sum.empty:
        print("\nPosterior summary\n", post_sum.round(4).to_string(index=False))
    print(f"\nOutputs: {out.resolve()}")
    if args.profile == "smoke":
        print("[note] smoke profile checks the code only; do not report its numbers.")


if __name__ == "__main__":
    main()
