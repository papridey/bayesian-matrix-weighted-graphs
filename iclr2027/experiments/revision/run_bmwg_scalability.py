#!/usr/bin/env python3
"""BMWG end-to-end dense scalability benchmark (no changes to ConeMALA).

Place this file next to gene_module_conemala_core.py and run it there.

For each graph size and generating seed, this driver:
  1. generates a connected bounded-degree graph and SPD edge truth;
  2. applies an exactly calibrated one-direction AIRM perturbation to one edge;
  3. generates independent Gaussian observations for baseline, candidate,
     and an independent same-truth null reference;
  4. fits all THREE context-specific Wishart BMWG posteriors with the original
     exact-MH ConeMALA core (unchanged), using independent starts around the
     Wishart prior mean and separately warmed pilot step-size tuning;
  5. records precomputation, burn-in, sampling, diagnostics and downstream
     posterior graph-comparison timings separately;
  6. reports sampler ESS/sec, split-Rhat, changed-edge recovery, and change
     localization. It does NOT claim any achieved convergence when a gate fails.

The script is self-contained as a benchmark driver; it intentionally imports
only the EXISTING gene_module_conemala_core module for the actual posterior
and MCMC kernel. Duplicating the sampler here could inadvertently benchmark a
non-identical inference procedure. Python dependencies: numpy, scipy, pandas,
threadpoolctl (for reproducible BLAS threading).

Examples:
  python3 run_bmwg_scalability.py --profile smoke --sizes 5 --seeds 11
  python3 run_bmwg_scalability.py --profile pilot --sizes 5,10,20 --seeds 11,22
  python3 run_bmwg_scalability.py --profile paper --sizes 5,10,20,50,100 \\
      --seeds 11,22,33,44,55 --strict
  python3 run_bmwg_scalability.py --profile paper --sizes 10,20,50 \\
      --topologies cycle,ring2 --seeds 11,22,33,44,55
  python3 run_bmwg_scalability.py --profile paper --sizes 20 \\
      --dimensions 2,3,5,8 --seeds 11,22,33,44,55

Important: --profile paper is computationally expensive on large graphs.
The fixed retained-draw budget facilitates scaling comparisons; if a graph
fails the convergence gate, lengthen the run rather than reporting a passing
result. `--strict` exits nonzero when any condition fails, AFTER saving it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy

try:
    from threadpoolctl import threadpool_limits, threadpool_info
except ImportError:
    threadpool_limits = None
    threadpool_info = None

import gene_module_conemala_core as core

VERSION = "BMWG-scaling-v1.4"
PROFILES = {
    "smoke": dict(chains=2, burn_in=8, retained=12, thin=1, pilot_burn=4,
                  pilot_retained=8, pair_draws=6),
    "pilot": dict(chains=4, burn_in=400, retained=500, thin=2, pilot_burn=300,
                  pilot_retained=150, pair_draws=100),
    "paper": dict(chains=4, burn_in=3000, retained=5000, thin=3, pilot_burn=600,
                  pilot_retained=200, pair_draws=1000),
}


def parse_csv_ints(s: str) -> List[int]:
    out = [int(x.strip()) for x in s.split(",") if x.strip()]
    if not out or len(out) != len(set(out)):
        raise ValueError("Provide a nonempty list with no repeated integers")
    return out


def parse_csv_strings(s: str) -> List[str]:
    out = [x.strip() for x in s.split(",") if x.strip()]
    if not out or len(out) != len(set(out)):
        raise ValueError("Provide a nonempty list with no repeated strings")
    return out


def cycle_edges(m: int, topology: str) -> Tuple[Tuple[int, int], ...]:
    if m < 5:
        raise ValueError("The graph generator needs m >= 5")
    hops = (1,) if topology == "cycle" else (1, 2)
    result = set()
    for i in range(m):
        for k in hops:
            j = (i + k) % m
            result.add((min(i, j), max(i, j)))
    edges = tuple(sorted(result))
    assert len(edges) == (m if topology == "cycle" else 2 * m), (
        "Unexpected edge count in bounded-degree graph")
    return edges


def planted_weights(q: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Generic version of the existing core's SPD planted-truth formula."""
    w = np.empty((q, d, d))
    for e in range(q):
        a = rng.normal(size=(d, d))
        c = core.sym(a @ a.T / d)
        c *= d / max(float(np.trace(c)), 1e-12)
        edge_scale = 0.75 + 0.50 * rng.random()
        w[e] = core.project_spd(edge_scale * (0.35 * np.eye(d) + 0.65 * c))
    return w


def perturb_one_direction(w: np.ndarray, edge_index: int, effect: float) -> np.ndarray:
    """Exact d_AI=AIRM geodesic with one nonzero log generalized eigenvalue."""
    out = w.copy()
    a = core.sym(w[edge_index]); d = a.shape[0]
    u = np.zeros(d); u[-1] = 1.0
    h = effect * np.outer(u, u)
    root, _ = core.spd_sqrt_and_inv_sqrt(a)
    out[edge_index] = core.sym(root @ core.sym_expm(h) @ root)
    dist = core.airm_distance(a, out[edge_index])
    if not np.isclose(dist, effect, rtol=1e-9, atol=1e-9):
        raise AssertionError(f"AIRM planted distance mismatch: {dist} vs {effect}")
    if not np.array_equal(np.delete(w, edge_index, axis=0),
                          np.delete(out, edge_index, axis=0)):
        raise AssertionError("Untouched edges have changed")
    return out


def stable_rng(*values: int) -> np.random.Generator:
    """Independent, reproducible streams without Python's randomized hash()."""
    return np.random.default_rng(np.random.SeedSequence([int(x) for x in values]))


def simulate_observations(w: np.ndarray, edges: Sequence[Tuple[int, int]], m: int,
                          d: int, n: int, rho: float,
                          rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    ops = core.make_edge_operators(edges, m, d)
    q = core.precision_from_weights(w, ops, rho)
    l = np.linalg.cholesky(q)
    # Q = L L^T: X = L^{-T} Z has covariance Q^{-1}.
    z = rng.standard_normal((m*d, n))
    y = np.linalg.solve(l.T, z).T
    if y.shape != (n, m*d) or not np.all(np.isfinite(y)):
        raise AssertionError("Generated observation shape/values invalid")
    return y, q



def targeted_gradient_audit(y: np.ndarray, w: np.ndarray,
                            edges: Sequence[Tuple[int,int]], m: int, d: int,
                            rho: float, nu: float, seed: int) -> Dict[str, float]:
    """Check actual generic-size Lebesgue score AND intrinsic potential score."""
    t0 = time.perf_counter()
    post = core.GeneModulePosterior(y, edges=edges, m=m, d=d, rho=rho,
                                    nu=nu, psi=np.eye(d)/nu)
    ev = post.evaluate(w)
    rng = stable_rng(seed, m, d, 90008)
    checked = sorted(set((0, post.e_count//2, post.e_count-1)))
    worst_l = worst_i = 0.0
    eps = 1e-6
    for e in checked:
        h = core.sample_standard_symmetric(d, rng)
        h /= max(float(np.linalg.norm(h)), 1e-12)
        plus = w.copy(); minus = w.copy()
        plus[e] = core.sym(plus[e] + eps*h)
        minus[e] = core.sym(minus[e] - eps*h)
        if not (core.is_spd(plus[e]) and core.is_spd(minus[e])):
            raise AssertionError("Finite-difference audit left SPD cone")
        ep = post.evaluate(plus); em = post.evaluate(minus)
        for key, attr, an, worst in (
            ("leb", "log_target_lebesgue", float(np.sum(ev.score_lebesgue[e]*h)), "worst_l"),
            ("intr", "phi_intrinsic", float(np.sum(ev.grad_phi[e]*h)), "worst_i"),
        ):
            fd = (getattr(ep,attr)-getattr(em,attr))/(2*eps)
            err = abs(fd-an)/max(1.0,abs(fd),abs(an))
            if key == "leb": worst_l = max(worst_l,err)
            else: worst_i = max(worst_i,err)
    if max(worst_l,worst_i)>1e-4:
        raise AssertionError(f"Generic graph gradient audit failed: Leb={worst_l}, intrinsic={worst_i}")
    return {"max_relative_lebesgue_score_error":worst_l,
            "max_relative_intrinsic_grad_error":worst_i,
            "edges_audited":checked,
            "audit_elapsed_sec":time.perf_counter()-t0}


def fit_initial(posterior: core.GeneModulePosterior, chain: int,
                seed: int) -> np.ndarray:
    """Dispersed, reproducible starts around the known Wishart prior MEAN.

    In the standard nu=d+2 parameterization, the Wishart mode is I_d/nu,
    far from its mean I_d. Starting at that mode can trap a chain when a
    step size was tuned in the posterior's typical set. This benchmark uses
    only the specified prior (never the planted truth) to initialize.
    The MH kernel itself is unchanged.
    """
    rng = stable_rng(seed, 9911, chain)
    base = posterior.nu * posterior.psi
    root, _ = core.spd_sqrt_and_inv_sqrt(base)
    global_scale = np.exp(0.22 * (chain - 1.5))
    weights = []
    for _ in range(posterior.e_count):
        tangent = 0.10 * core.sample_standard_symmetric(posterior.d, rng)
        weights.append(global_scale * core.sym(root @ core.sym_expm(tangent) @ root))
    return np.asarray(weights)


def tune_step(posterior: core.GeneModulePosterior, args: argparse.Namespace,
              context_seed: int) -> Tuple[float, List[Dict[str, float]], float]:
    """Tune from a common, independently warmed state (never during production).

    In v1.3, each candidate h was judged after a very short burn-in *at that
    same h*, starting near the Wishart mode. On large graphs this conflated
    slow movement from the initial state with stationary MH acceptance, and
    caused spurious rejection of larger useful steps. We instead reach a
    typical region using a conservative warm-up, then evaluate all h's from
    precisely the same warmed state. No truth or production draws are used.
    """
    if args.no_tune:
        return float(args.step_size), [], 0.0
    start = time.perf_counter()
    initial = fit_initial(posterior, 0, context_seed)
    warm_h = float(args.step_size * 0.25)
    # A larger graph may need a smaller safe warm-up step. These are discarded
    # adaptation transitions; no warm-up state is fed to the production chains.
    warm_history = []
    for attempt in range(7):
        w = core.run_conemala_chain(
            posterior, initial, burn_in=0, retained=args.pilot_burn, thin=1,
            step_size=warm_h, seed=context_seed+450000+attempt)
        warm_history.append({"h":float(warm_h),
                             "acceptance":float(w.acceptance),
                             "failure_rate":float(w.numerical_failure_rate)})
        if w.numerical_failure_rate == 0.0 and w.acceptance >= 0.30:
            break
        warm_h *= 0.5
    else:
        raise RuntimeError("Could not establish a safe pilot warm-up step; "
                           f"context_seed={context_seed}, history={warm_history}")
    warmed = w.samples[-1].copy()
    target_accept = 0.70
    trials: List[Dict[str, float]] = []
    trial_count = 0

    def run_trial(h: float) -> Dict[str, float]:
        nonlocal trial_count
        if any(abs(h-t["h"]) < 1e-13 for t in trials):
            return next(t for t in trials if abs(h-t["h"]) < 1e-13)
        k = trial_count; trial_count += 1
        result = core.run_conemala_chain(
            posterior, warmed, burn_in=0,
            retained=args.pilot_retained, thin=1, step_size=h,
            seed=context_seed+100000+k)
        row={"h":float(h), "acceptance":float(result.acceptance),
             "failure_rate":float(result.numerical_failure_rate),
             "warmup_step":float(warm_h),
             "warmup_acceptance":float(w.acceptance),
             "warmup_trials":int(len(warm_history)),
             "warmup_history":warm_history}
        trials.append(row)
        return row

    for fac in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        run_trial(warm_h * fac)

    # Expand the grid only if the target is not bracketed, then refine the
    # bracket on the log-step scale. An h is not chosen from unreliable
    # zero-acceptance trials unless every step fails, in which case we error.
    for _ in range(5):
        viable=[t for t in trials if t["failure_rate"] == 0.0]
        if not viable:
            raise RuntimeError("All pilot step sizes caused numerical failures")
        under=[t for t in viable if t["acceptance"] <= target_accept]
        over=[t for t in viable if t["acceptance"] >= target_accept]
        if under and over:
            break
        if not under:
            run_trial(max(t["h"] for t in trials) * 2)
        else:
            run_trial(min(t["h"] for t in trials) / 2)

    for _ in range(3):
        viable=sorted((t for t in trials if t["failure_rate"] == 0.0),
                      key=lambda t:t["h"])
        brackets=[(a,b) for a,b in zip(viable[:-1],viable[1:])
                  if ((a["acceptance"]-target_accept) *
                      (b["acceptance"]-target_accept)) < 0]
        if not brackets:
            break
        a,b=min(brackets, key=lambda ab:abs(ab[0]["acceptance"]-target_accept)
                                   +abs(ab[1]["acceptance"]-target_accept))
        run_trial(float(np.sqrt(a["h"]*b["h"])))

    viable=[t for t in trials if t["failure_rate"] == 0.0]
    if not viable or max(t["acceptance"] for t in viable) <= 0.05:
        raise RuntimeError("No usable pilot step size found after warm-up")
    chosen=min(viable,key=lambda t:(abs(t["acceptance"]-target_accept),
                                    t["failure_rate"]))
    return float(chosen["h"]), trials, time.perf_counter()-start


def diagnostic_table(posterior: core.GeneModulePosterior,
                     samples: np.ndarray, chain_results: Sequence[core.ChainResult],
                     changed_edge: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Original core's four diagnostics plus auditable edge-level checks."""
    main = core.summarize_diagnostics(posterior, samples, chain_results)
    c, s = samples.shape[:2]
    extra = {
        "changed_edge_W00": samples[:, :, changed_edge, 0, 0],
        "changed_edge_W01": samples[:, :, changed_edge, 0, 1],
        "changed_edge_last_diag": samples[:, :, changed_edge, -1, -1],
        "last_edge_trace": np.trace(samples[:, :, -1], axis1=-2, axis2=-1),
    }
    rows = []
    for key, v in extra.items():
        v = np.asarray(v)
        assert v.shape == (c, s)
        rows.append({"quantity": key,
                     "rank_split_rhat": core.rank_normalized_split_rhat(v),
                     "ess": core.effective_sample_size(v),
                     "mean": float(np.mean(v)),
                     "sd": float(np.std(v, ddof=1))})
    return main, pd.DataFrame(rows)


def run_context(y: np.ndarray, edges: Sequence[Tuple[int, int]],
                m: int, d: int, rho: float, nu: float,
                args: argparse.Namespace, chain_seed: int,
                edge_index: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    post = core.GeneModulePosterior(y, edges=edges, m=m, d=d, rho=rho,
                                   nu=nu, psi=np.eye(d)/nu)
    precompute_sec = time.perf_counter()-t0
    h, pilot_trials, tuning_sec = tune_step(post, args, chain_seed)
    results: List[core.ChainResult] = []
    chain_wall: List[float] = []
    for c in range(args.chains):
        init = fit_initial(post, c, chain_seed)
        t1 = time.perf_counter()
        r = core.run_conemala_chain(post, init, burn_in=args.burn_in,
                                    retained=args.retained, thin=args.thin,
                                    step_size=h, seed=chain_seed+1000+c)
        chain_wall.append(time.perf_counter()-t1)
        results.append(r)
        print(f"      chain {c+1}/{args.chains}: accept={r.acceptance:.3f} "
              f"fail={r.numerical_failure_rate:.4f} wall={chain_wall[-1]:.2f}s", flush=True)
    samples = np.stack([r.samples for r in results], axis=0)
    t2 = time.perf_counter()
    diag, extra_diag = diagnostic_table(post, samples, results, edge_index)
    diag_seconds = time.perf_counter()-t2
    main_rhat = float(diag.rank_split_rhat.max()); main_ess = float(diag.ess.min())
    extra_rhat = float(extra_diag.rank_split_rhat.max()); extra_ess = float(extra_diag.ess.min())
    prod_failure = float(max(r.numerical_failure_rate for r in results))
    basic_pass = bool(main_rhat <= args.max_rhat and main_ess >= args.min_ess
                      and prod_failure == 0.0)
    extended_pass = bool(basic_pass and extra_rhat <= args.max_rhat
                         and extra_ess >= args.min_ess)
    prod_seconds = sum(r.runtime_sec for r in results)
    fit_seconds = precompute_sec + tuning_sec + sum(chain_wall) + diag_seconds
    global_ess = float(diag.loc[diag.quantity == "logdet_Q", "ess"].iloc[0])
    return {
        "mean_w": samples.mean(axis=(0, 1)),
        "samples": samples,
        "diag": diag, "extra_diag": extra_diag,
        "statistics": {
            "precompute_sec": precompute_sec,
            "tuning_sec": tuning_sec,
            "chain_wall_sec_total": float(sum(chain_wall)),
            "production_sec_total": float(prod_seconds),
            "burn_and_initialization_sec_total": float(sum(chain_wall)-prod_seconds),
            "diagnostics_sec": diag_seconds,
            "fit_sec_total": fit_seconds,
            "step_size": float(h),
            "pilot_trials": pilot_trials,
            "acceptance_mean": float(np.mean([r.acceptance for r in results])),
            "burn_acceptance_mean": float(np.mean([r.burn_acceptance for r in results])),
            "failure_rate_max": prod_failure,
            "max_split_rhat": main_rhat,
            "min_ess": main_ess,
            "max_extra_split_rhat": extra_rhat,
            "min_extra_ess": extra_ess,
            "basic_gate_pass": basic_pass,
            "extended_gate_pass": extended_pass,
            "ess_logdet_per_sec": float(global_ess/max(prod_seconds, 1e-12)),
            "ess_min_per_sec": float(main_ess/max(prod_seconds, 1e-12)),
            "time_per_1000_transitions_sec": float(1000*prod_seconds / max(1, args.chains*args.retained*args.thin)),
            "retained_draws_total": int(args.chains*args.retained),
            "production_transitions_total": int(args.chains*args.retained*args.thin),
        },
    }


def geom_compare(fit0: Dict[str, Any], fit1: Dict[str, Any],
                 fit_null: Dict[str, Any], true0: np.ndarray,
                 true1: np.ndarray, edge_index: int,
                 draws: int, seed: int) -> Dict[str, Any]:
    """Full BMWG comparison, including separate same-truth null calibration.

    D_change and D_null are independently paired draws from their respective
    posteriors; baseline indices are resampled independently between the two
    distributions before estimating R_e = P(D_change > D_null | data).
    """
    t0 = time.perf_counter()
    w0 = fit0["mean_w"]; w1 = fit1["mean_w"]
    q = w0.shape[0]
    postmean_d = np.asarray([core.airm_distance(w0[e],w1[e]) for e in range(q)])
    s0 = fit0["samples"].reshape(-1,*w0.shape)
    s1 = fit1["samples"].reshape(-1,*w0.shape)
    sn = fit_null["samples"].reshape(-1,*w0.shape)
    rng = stable_rng(seed,335578)
    c0 = rng.integers(0,len(s0),size=draws)
    c1 = rng.integers(0,len(s1),size=draws)
    n0 = rng.integers(0,len(s0),size=draws)
    n1 = rng.integers(0,len(sn),size=draws)
    change_dist = np.empty((draws,q))
    null_dist = np.empty((draws,q))
    for j in range(draws):
        for e in range(q):
            change_dist[j,e] = core.airm_distance(s0[c0[j],e],s1[c1[j],e])
            null_dist[j,e] = core.airm_distance(s0[n0[j],e],sn[n1[j],e])
    detect_prob = (change_dist>null_dist).mean(axis=0)
    elapsed=time.perf_counter()-t0
    changed = postmean_d[edge_index]
    true_d = core.airm_distance(true0[edge_index],true1[edge_index])
    rank=1+int(np.sum(postmean_d>changed+1e-12))
    deformation_true=true1[edge_index]-true0[edge_index]
    deformation_est=w1[edge_index]-w0[edge_index]
    denom=max(float(np.linalg.norm(deformation_true)),1e-12)
    err_def=float(np.linalg.norm(deformation_est-deformation_true)/denom)
    err_cand=float(np.linalg.norm(w1[edge_index]-true1[edge_index])/
                   max(np.linalg.norm(true1[edge_index]),1e-12))
    lower,upper=np.quantile(change_dist[:,edge_index],[0.05,0.95])
    detection_threshold=0.95
    return {
        "geometry_sec":elapsed,
        "changed_edge_true_distance":float(true_d),
        "changed_edge_est_distance":float(changed),
        "changed_edge_rank":rank,
        "changed_edge_top1":bool(rank==1),
        "changed_edge_deformation_error":err_def,
        "changed_edge_candidate_error":err_cand,
        "changed_edge_draw_median":float(np.median(change_dist[:,edge_index])),
        "changed_edge_draw_q05":float(lower),
        "changed_edge_draw_q95":float(upper),
        "changed_edge_null_draw_median":float(np.median(null_dist[:,edge_index])),
        "changed_edge_detection_probability":float(detect_prob[edge_index]),
        "changed_edge_detected":bool(detect_prob[edge_index]>=detection_threshold),
        "unchanged_edges_false_positives":int(np.sum(np.delete(detect_prob,edge_index)>=detection_threshold)),
        "unchanged_edges_count":q-1,
        "unchanged_edges_max_postmean_distance":float(np.max(np.delete(postmean_d,edge_index))),
        "draw_pair_count":int(draws),
        "postmean_d_all_edges":postmean_d,
        "detection_probability_all_edges":detect_prob,
    }


def file_sha256(p: Path) -> str:
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def config_signature(args: argparse.Namespace, m: int, d: int,
                     topology: str, seed: int, core_hash: str,
                     driver_hash: str) -> str:
    kept = {k:v for k,v in vars(args).items()
            if k not in {"output_dir","strict","resume","overwrite",
                         "sizes","dimensions","topologies","seeds"}}
    payload={"version":VERSION,"core_sha256":core_hash,
             "driver_sha256":driver_hash,"args":kept,
             "m":m,"d":d,"topology":topology,"seed":seed}
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def jsonable(obj: Any) -> Any:
    if isinstance(obj, np.generic): return obj.item()
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, Path): return str(obj)
    if isinstance(obj, dict): return {k: jsonable(v) for k,v in obj.items()}
    if isinstance(obj, (list,tuple)): return [jsonable(x) for x in obj]
    return obj


def save_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(jsonable(obj), indent=2, sort_keys=True))
    tmp.replace(path)


def output_dir(args: argparse.Namespace, m: int, d: int, topology: str,
               seed: int) -> Path:
    return Path(args.output_dir)/args.profile/f"{topology}_m{m}_d{d}_n{args.n_obs}"/f"seed_{seed}"


def run_one(args: argparse.Namespace, m: int, d: int, topology: str,
            seed: int, core_hash: str, driver_hash: str) -> Dict[str, Any]:
    out=output_dir(args,m,d,topology,seed)
    signature=config_signature(args,m,d,topology,seed,core_hash,driver_hash)
    if (out/"summary.json").exists() and args.resume and not args.overwrite:
        existing=json.loads((out/"summary.json").read_text())
        if existing.get("config_signature")==signature:
            print(f"  [resume] {out}",flush=True)
            return existing
        raise RuntimeError(f"Different configuration already exists: {out}; "
                           "use --overwrite or another output directory")
    print(f"\n[BMWG] {topology} m={m} d={d} n={args.n_obs} seed={seed}",flush=True)
    start=time.perf_counter()
    edges=cycle_edges(m,topology)
    q=len(edges);p=m*d
    # Three simultaneously resident sample arrays plus modest array overhead.
    estimated_samples_bytes=3*args.chains*args.retained*q*d*d*8
    if estimated_samples_bytes*1.5>args.memory_limit_gib*1024**3:
        raise MemoryError(f"Samples may exceed {args.memory_limit_gib} GiB; "
                          "raise --memory-limit-gib only with adequate RAM")
    graph_code=1 if topology=="cycle" else 2
    truth_rng=stable_rng(seed,m,d,graph_code,70001)
    data0_rng=stable_rng(seed,m,d,graph_code,70002)
    data1_rng=stable_rng(seed,m,d,graph_code,70003)
    null_rng=stable_rng(seed,m,d,graph_code,70004)
    t0=time.perf_counter()
    w0_true=planted_weights(q,d,truth_rng)
    changed_edge=0
    assert edges[changed_edge]==(0,1)
    w1_true=perturb_one_direction(w0_true,changed_edge,args.effect)
    y0,q0=simulate_observations(w0_true,edges,m,d,args.n_obs,args.rho,data0_rng)
    y1,q1=simulate_observations(w1_true,edges,m,d,args.n_obs,args.rho,data1_rng)
    y_null,qnull=simulate_observations(w0_true,edges,m,d,args.n_obs,args.rho,null_rng)
    data_sec=time.perf_counter()-t0
    if not (np.array_equal(q0,qnull) and np.linalg.eigvalsh(q0).min()>0
            and np.linalg.eigvalsh(q1).min()>0):
        raise AssertionError("Invalid precision or same-truth null")
    nu=d+2.0
    audit=targeted_gradient_audit(y0,w0_true,edges,m,d,args.rho,nu,seed)
    # Measure a direct posterior value-and-gradient evaluation independently.
    # Extra benchmarking is excluded from end-to-end inference time.
    eb0=time.perf_counter()
    benchmark_posterior=core.GeneModulePosterior(y0,edges=edges,m=m,d=d,
                                                rho=args.rho,nu=nu,psi=np.eye(d)/nu)
    benchmark_posterior.evaluate(w0_true) # untimed warmup
    et0=time.perf_counter()
    for _ in range(args.eval_repeats):
        benchmark_posterior.evaluate(w0_true)
    eval_per_call_sec=(time.perf_counter()-et0)/args.eval_repeats
    eval_benchmark_overhead_sec=time.perf_counter()-eb0
    print(f"    p={p} edges={q} Wishart nu={nu:g}, prior mean I_d",flush=True)
    fits={}
    for idx,(name,y) in enumerate((("baseline",y0),("candidate",y1),
                                   ("null_repeat",y_null))):
        print(f"    [{name}]",flush=True)
        fits[name]=run_context(y,edges,m,d,args.rho,nu,args,
                               chain_seed=1000000+idx*1000000+seed*1000+m*17+d*7+graph_code,
                               edge_index=changed_edge)
    comp=geom_compare(fits["baseline"],fits["candidate"],fits["null_repeat"],
                      w0_true,w1_true,changed_edge,args.pair_draws,
                      seed+1000*m+100*d+graph_code)
    compute_sec=time.perf_counter()-start-audit["audit_elapsed_sec"]-eval_benchmark_overhead_sec
    stats={name:fits[name]["statistics"] for name in fits}
    basic_pass=all(st["basic_gate_pass"] for st in stats.values())
    extended_pass=all(st["extended_gate_pass"] for st in stats.values())
    prod_sec=sum(st["production_sec_total"] for st in stats.values())
    ntrans=3*args.chains*args.retained*args.thin
    inference_sec=compute_sec-data_sec
    row=dict(
        version=VERSION,seed=seed,topology=topology,m=m,d=d,p=p,q=q,
        n_edge_parameters=int(q*d*(d+1)//2),
        n_obs=args.n_obs,rho=args.rho,wishart_nu=nu,wishart_scale=1/nu,
        effect_target=args.effect,changed_edge_index=changed_edge,
        changed_edge=str(edges[changed_edge]),n_contexts=3,
        n_chains=args.chains,burn_in=args.burn_in,
        retained_per_chain=args.retained,thin=args.thin,
        total_production_transitions=ntrans,
        data_generation_sec=data_sec,
        validation_gradient_audit_sec=audit["audit_elapsed_sec"],
        posterior_evaluation_ms=1000*eval_per_call_sec,
        validation_eval_benchmark_sec=eval_benchmark_overhead_sec,
        baseline_precompute_sec=stats["baseline"]["precompute_sec"],
        candidate_precompute_sec=stats["candidate"]["precompute_sec"],
        null_precompute_sec=stats["null_repeat"]["precompute_sec"],
        tuning_sec=sum(st["tuning_sec"] for st in stats.values()),
        baseline_chain_wall_sec=stats["baseline"]["chain_wall_sec_total"],
        candidate_chain_wall_sec=stats["candidate"]["chain_wall_sec_total"],
        null_chain_wall_sec=stats["null_repeat"]["chain_wall_sec_total"],
        production_sec_total=prod_sec,
        diagnostics_sec=sum(st["diagnostics_sec"] for st in stats.values()),
        geometry_sec=comp["geometry_sec"],
        workflow_compute_sec=compute_sec,
        inference_compute_sec=inference_sec,
        posterior_fit_sec_total=sum(st["fit_sec_total"] for st in stats.values()),
        sec_per_1000_production_transitions=1000*prod_sec/max(ntrans,1),
        total_production_transitions_per_sec=ntrans/max(prod_sec,1e-12),
        baseline_step_size=stats["baseline"]["step_size"],
        candidate_step_size=stats["candidate"]["step_size"],
        null_step_size=stats["null_repeat"]["step_size"],
        baseline_acceptance=stats["baseline"]["acceptance_mean"],
        candidate_acceptance=stats["candidate"]["acceptance_mean"],
        null_acceptance=stats["null_repeat"]["acceptance_mean"],
        max_production_failure_rate=max(st["failure_rate_max"] for st in stats.values()),
        max_split_rhat=max(st["max_split_rhat"] for st in stats.values()),
        min_ess=min(st["min_ess"] for st in stats.values()),
        max_extended_rhat=max(max(st["max_extra_split_rhat"],st["max_split_rhat"])
                              for st in stats.values()),
        min_extended_ess=min(min(st["min_extra_ess"],st["min_ess"])
                             for st in stats.values()),
        basic_diagnostic_gate_pass=bool(basic_pass),
        extended_diagnostic_gate_pass=bool(extended_pass),
        baseline_min_ess_per_sec=stats["baseline"]["ess_min_per_sec"],
        candidate_min_ess_per_sec=stats["candidate"]["ess_min_per_sec"],
        null_min_ess_per_sec=stats["null_repeat"]["ess_min_per_sec"],
        baseline_logdet_ess_per_sec=stats["baseline"]["ess_logdet_per_sec"],
        candidate_logdet_ess_per_sec=stats["candidate"]["ess_logdet_per_sec"],
        null_logdet_ess_per_sec=stats["null_repeat"]["ess_logdet_per_sec"],
        **{k:v for k,v in comp.items()
           if k not in ("postmean_d_all_edges","detection_probability_all_edges","geometry_sec")},
    )
    out.mkdir(parents=True,exist_ok=True)
    for name,fit in fits.items():
        fit["diag"].to_csv(out/f"{name}_diagnostics.csv",index=False)
        fit["extra_diag"].to_csv(out/f"{name}_extra_diagnostics.csv",index=False)
    np.savez_compressed(out/"posterior_means_truth.npz",
                        W0_mean=fits["baseline"]["mean_w"],
                        W1_mean=fits["candidate"]["mean_w"],
                        Wnull_mean=fits["null_repeat"]["mean_w"],
                        W0_true=w0_true,W1_true=w1_true,
                        edges=np.asarray(edges),
                        estimated_edge_distances=comp["postmean_d_all_edges"],
                        posterior_detection_probabilities=comp["detection_probability_all_edges"])
    if args.save_samples:
        for name,fit in fits.items():
            np.savez_compressed(out/f"{name}_posterior_samples.npz",
                                samples_by_chain=fit["samples"])
    report={
        "config_signature":signature,"parameters":row,
        "sampler_by_context":stats,
        "environment":env_info(),"core_sha256":core_hash,
        "driver_sha256":driver_hash,"gradient_audit":audit,
        "experiment_definition":{
            "data":"Three independently sampled Gaussian contexts: baseline, candidate, same-truth null",
            "deformation":"Single-edge AIRM geodesic: true log eigs (0,...,0,effect)",
            "detection":"P(D_candidate > D_null | data), independently paired draws",
            "initialization":"Dispersed starts centered on the specified Wishart prior mean, without using the planted truth",
            "tuning":"Common separately warmed pilot state, log-step bracketing and refinement; frozen production h",
            "ess_time":"Per-context ESS divided by serial sum of production-chain wall seconds",
            "timing_note":"Workflow compute includes model/data/pilot/burn/production/diagnostics/geometry; excludes audits, extra evaluation benchmark, disk saving",
        }}
    save_json(out/"summary.json",report)
    print(f"    basic_gate={basic_pass} extended_gate={extended_pass} "
          f"Rhat={row['max_split_rhat']:.3f} minESS={row['min_ess']:.1f} "
          f"R_changed={comp['changed_edge_detection_probability']:.3f} "
          f"workflow={compute_sec:.1f}s",flush=True)
    return report


def env_info() -> Dict[str, Any]:
    return {"python":sys.version.split()[0], "platform":platform.platform(),
            "numpy":np.__version__,"scipy":scipy.__version__,
            "pandas":pd.__version__,"cpu_count":os.cpu_count(),
            "machine":platform.machine(),
            "threadpools":(threadpool_info() if threadpool_info else "unavailable")}


def aggregate(args: argparse.Namespace) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Rebuild from completed runs, so resumed sessions remain auditable."""
    rows = []
    for path in sorted((Path(args.output_dir)/args.profile).glob("*/seed_*/summary.json")):
        obj = json.loads(path.read_text())
        rows.append(obj["parameters"])
    df = pd.DataFrame(rows)
    if df.empty: return df, pd.DataFrame()
    grouping = ["topology","m","d","p","q","n_obs"]
    numeric = ["workflow_compute_sec","inference_compute_sec","posterior_fit_sec_total",
               "posterior_evaluation_ms",
               "sec_per_1000_production_transitions",
               "production_sec_total","geometry_sec", "data_generation_sec",
               "max_split_rhat","min_ess","max_extended_rhat","min_extended_ess",
               "baseline_min_ess_per_sec","candidate_min_ess_per_sec",
               "changed_edge_deformation_error","changed_edge_candidate_error",
               "changed_edge_est_distance","changed_edge_rank",
               "changed_edge_detection_probability","unchanged_edges_false_positives"]
    summary = df.groupby(grouping,as_index=False).agg(
        n_seeds=("seed","nunique"),
        **{c+"_mean":(c,"mean") for c in numeric},
        **{c+"_sd":(c,"std") for c in numeric},
        basic_gates_passed=("basic_diagnostic_gate_pass","sum"),
        extended_gates_passed=("extended_diagnostic_gate_pass","sum"),
        top1_localization_fraction=("changed_edge_top1","mean"),
    )
    return df, summary


def parse_args() -> argparse.Namespace:
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile",choices=PROFILES,default="pilot")
    p.add_argument("--sizes",default="5,10,20,50,100")
    p.add_argument("--dimensions",default="3")
    p.add_argument("--topologies",default="cycle",help="cycle or ring2, comma separated")
    p.add_argument("--seeds",default="11,22,33,44,55")
    p.add_argument("--n-obs",type=int,default=500)
    p.add_argument("--eval-repeats",type=int,default=10,
                   help="Direct posterior value+gradient timing repetitions")
    p.add_argument("--effect",type=float,default=1.0)
    p.add_argument("--rho",type=float,default=0.5)
    p.add_argument("--chains",type=int,default=None)
    p.add_argument("--burn-in",type=int,default=None)
    p.add_argument("--retained",type=int,default=None)
    p.add_argument("--thin",type=int,default=None)
    p.add_argument("--pair-draws",type=int,default=None)
    p.add_argument("--pilot-burn",type=int,default=None)
    p.add_argument("--pilot-retained",type=int,default=None)
    p.add_argument("--step-size",type=float,default=0.0032,
                   help="Tuning scale for n=500; safe warm-up at h/4 followed by adaptive bracket search")
    p.add_argument("--no-tune",action="store_true",help="Use fixed --step-size for each context")
    p.add_argument("--max-rhat",type=float,default=1.05)
    p.add_argument("--min-ess",type=float,default=400)
    p.add_argument("--memory-limit-gib",type=float,default=3.0)
    p.add_argument("--blas-threads",type=int,default=1)
    p.add_argument("--save-samples",action="store_true")
    p.add_argument("--output-dir",default="results_rebuttal/scalability")
    p.add_argument("--resume",action="store_true",default=True)
    p.add_argument("--overwrite",action="store_true",help="Rerun existing scenario")
    p.add_argument("--strict",action="store_true",help="Exit nonzero if a completed run fails a diagnostic gate")
    args=p.parse_args()
    defaults=PROFILES[args.profile]
    for field in ("chains","burn_in","retained","thin","pair_draws","pilot_burn","pilot_retained"):
        if getattr(args,field) is None: setattr(args,field,defaults[field])
    args.sizes=parse_csv_ints(args.sizes)
    args.dimensions=parse_csv_ints(args.dimensions)
    args.topologies=parse_csv_strings(args.topologies)
    args.seeds=parse_csv_ints(args.seeds)
    if any(m<5 for m in args.sizes) or any(d<2 for d in args.dimensions):
        p.error("Graph sizes must be >=5 and block dimensions >=2")
    if any(t not in ("cycle","ring2") for t in args.topologies):
        p.error("Topologies must be cycle or ring2")
    if min(args.n_obs,args.chains,args.retained,args.thin,args.pair_draws,
           args.pilot_burn,args.pilot_retained,args.blas_threads,args.eval_repeats) <= 0:
        p.error("Counts must be positive")
    if args.n_obs<2 or args.chains<2 or args.retained<8 or args.burn_in<0:
        p.error("n>=2, chains>=2, retained>=8, burn>=0 required")
    if args.rho<=0 or args.step_size<=0 or args.effect<=0 or args.memory_limit_gib<=0:
        p.error("rho, step-size, effect and memory-limit must be positive")
    if not (0<args.max_rhat) or args.min_ess<1:
        p.error("Invalid diagnostics gate")
    return args


def main() -> None:
    args=parse_args()
    if threadpool_limits is None:
        raise RuntimeError("The threadpoolctl package is required. Run: python3 -m pip install threadpoolctl")
    core_file=Path(core.__file__).resolve()
    core_hash=file_sha256(core_file)
    script_hash=file_sha256(Path(__file__).resolve())
    out=Path(args.output_dir)/args.profile;out.mkdir(parents=True,exist_ok=True)
    print(f"[info] {VERSION} core={core_file} core_sha256={core_hash[:12]}")
    print("[info] Warmed-state step tuning is pilot-only; each production chain has a frozen step size.")
    save_json(out/"benchmark_config.json",{**vars(args),"core_sha256":core_hash,
                                           "driver_sha256":script_hash,"environment":env_info()})
    failed=[]
    with threadpool_limits(limits=args.blas_threads):
        for topology in args.topologies:
            for d in args.dimensions:
                for m in args.sizes:
                    for seed in args.seeds:
                        obj=run_one(args,m,d,topology,seed,core_hash,script_hash)
                        row=obj["parameters"]
                        if not row["basic_diagnostic_gate_pass"]:
                            failed.append((topology,m,d,seed))
                        df, sm=aggregate(args)
                        df.to_csv(out/"scaling_by_seed.csv",index=False)
                        sm.to_csv(out/"scaling_summary.csv",index=False)
    print(f"\n[done] {len(df)} completed condition(s); "
          f"basic-gate failures={len(failed)}")
    print(f"Outputs: {out.resolve()}")
    if failed:
        print("Conditions with failed gates:",failed)
    if failed and args.strict:
        raise SystemExit(2)


if __name__=="__main__":
    main()
