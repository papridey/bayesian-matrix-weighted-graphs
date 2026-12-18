#!/usr/bin/env python3
"""Same-model BMWG-MAP versus saved Bayesian posterior means.

MAP is the maximum of the posterior *density with respect to product
Lebesgue measure on independent symmetric edge-matrix entries*.  We optimize
its negative log density in log-Cholesky coordinates WITHOUT adding a
change-of-variables Jacobian to the optimization objective.

Numerical MAP acceptance requires BOTH:
  (1) a successful SciPy optimizer termination for the selected candidate;
  (2) ||d(-log pi_Leb)/dz||_infinity < --grad-tol (default 1e-3).
The optimizer history is recorded in optimization.json for every condition.
Nothing in the data, prior, likelihood, or recovery metrics is changed.
"""
import argparse
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize

import gene_module_conemala_core as core
from experiment_common import (
    find_root, cases, read_data, posterior, measure, dump_json, save_records,
    parse_ints, parse_floats, parse_strings,
)


# A failure sentinel is never accepted as a valid objective at the solution.
BAD_OBJECTIVE = 1e80
OBJECTIVE_TIE_TOL = 1e-7


def unpack(z, d=3, e_count=6):
    z = np.asarray(z, dtype=float).reshape(e_count, d * (d + 1) // 2)
    w = np.empty((e_count, d, d))
    ls = []
    for e in range(e_count):
        L = np.zeros((d, d))
        k = 0
        for i in range(d):
            for j in range(i + 1):
                L[i, j] = np.exp(z[e, k]) if i == j else z[e, k]
                k += 1
        ls.append(L)
        w[e] = L @ L.T
    return w, ls


def pack(w):
    parts = []
    for x in w:
        L = np.linalg.cholesky(core.project_spd(x))
        for i in range(L.shape[0]):
            for j in range(i + 1):
                parts.append(np.log(L[i, j]) if i == j else L[i, j])
    return np.array(parts, dtype=float)


def objective(z, post):
    """Negative log posterior wrt W-Lebesgue, differentiated through W=L L^T.

    No log-Cholesky Jacobian is added: adding it would define a different MAP.
    """
    try:
        with np.errstate(over='raise', divide='raise', invalid='raise'):
            w, ls = unpack(z, post.d, post.e_count)
            ev = post.evaluate(w)
            grad_z = []
            for e, L in enumerate(ls):
                gl = 2.0 * ev.score_lebesgue[e] @ L
                for i in range(post.d):
                    for j in range(i + 1):
                        grad_z.append(-gl[i, j] * (L[i, j] if i == j else 1.0))
            f = float(-ev.log_target_lebesgue)
            grad_z = np.asarray(grad_z, dtype=float)
            if not np.isfinite(f) or not np.all(np.isfinite(grad_z)):
                raise FloatingPointError('Nonfinite objective or gradient')
            return f, grad_z
    except (np.linalg.LinAlgError, FloatingPointError, OverflowError, ValueError):
        # Let optimizers backtrack. Critically, these sentinel outputs are
        # explicitly disqualified by _inspect_result, even if SciPy says success.
        return BAD_OBJECTIVE, np.zeros_like(np.asarray(z, dtype=float))


def _inspect_result(r, post, method, grad_tol):
    """Inspect the actual final point, not just SciPy's convergence flag."""
    f, g = objective(r.x, post)
    grad_inf = float(np.max(np.abs(g))) if np.all(np.isfinite(g)) else float('inf')
    valid = bool(np.isfinite(f) and f < BAD_OBJECTIVE * 0.1
                 and np.isfinite(grad_inf) and np.all(np.isfinite(r.x)))
    opt_success = bool(r.success)
    passed = bool(valid and opt_success and grad_inf < grad_tol)
    return {
        'method': method,
        'x': np.array(r.x, copy=True),
        'fun': float(f),
        'grad_inf': grad_inf,
        'valid': valid,
        'optimizer_success': opt_success,
        'success': passed,
        'message': str(r.message),
        'nit': int(getattr(r, 'nit', 0)),
    }


def _public_trial(c):
    return {key: value for key, value in c.items() if key != 'x'}


def fit_map(y, rho, nu, n_starts, maxiter, seed, grad_tol=1e-3):
    if n_starts < 1 or maxiter < 1 or grad_tol <= 0:
        raise ValueError('Require starts >= 1, maxiter >= 1, grad_tol > 0')
    post = posterior(y, nu, rho)
    rng = np.random.default_rng(seed)
    starts = [np.repeat(np.eye(post.d)[None, :, :], post.e_count, axis=0)]
    for _ in range(n_starts - 1):
        starts.append(np.stack([
            core.project_spd(np.eye(post.d)
                             + 0.25 * rng.normal(size=(post.d, post.d)))
            for _ in range(post.e_count)
        ]))

    lbfgs_options = {
        'maxiter': maxiter, 'ftol': 1e-14,
        'gtol': min(1e-8, grad_tol / 100.0),
        'maxls': 60, 'maxcor': 20,
    }
    trials = []
    candidates = []
    start_time = time.monotonic()

    for start_idx, init in enumerate(starts):
        history = []
        r = minimize(objective, pack(init), args=(post,),
                     method='L-BFGS-B', jac=True, options=lbfgs_options)
        initial = _inspect_result(r, post, 'L-BFGS-B', grad_tol)
        history.append(initial)
        best_for_restart = initial

        # Refine a non-successful or insufficiently stationary first pass.
        # Use BFGS as a polish, followed by a fresh L-BFGS-B run so the final
        # selected point has a verifiable SciPy success flag.
        if initial['valid'] and (not initial['success']
                                 or initial['grad_inf'] >= min(1e-4, grad_tol / 10.0)):
            r_bfgs = minimize(
                objective, initial['x'], args=(post,), method='BFGS', jac=True,
                options={'gtol': min(1e-7, grad_tol / 100.0),
                         'maxiter': max(500, maxiter // 2)},
            )
            polished = _inspect_result(r_bfgs, post, 'BFGS-polish', grad_tol)
            history.append(polished)
            if (polished['valid']
                    and polished['fun'] <= initial['fun'] + OBJECTIVE_TIE_TOL
                    and (polished['grad_inf'] < initial['grad_inf']
                         or polished['success'])):
                best_for_restart = polished

            # A final L-BFGS-B call can certify successful termination even
            # when BFGS reports precision-loss at a nearly stationary point.
            r_restarted = minimize(
                objective, best_for_restart['x'], args=(post,),
                method='L-BFGS-B', jac=True, options=lbfgs_options,
            )
            history.append(_inspect_result(r_restarted, post,
                                            'L-BFGS-B-restart', grad_tol))

        # Among stages with comparable objective values, prefer candidates
        # meeting BOTH the SciPy termination and stationarity criteria.
        valid_stages = [c for c in history if c['valid']]
        if valid_stages:
            f_min = min(c['fun'] for c in valid_stages)
            near = [c for c in valid_stages
                    if c['fun'] <= f_min + OBJECTIVE_TIE_TOL]
            passed_stages = [c for c in near if c['success']]
            selected = min(passed_stages or near,
                           key=lambda c: (not c['success'], c['grad_inf']))
            candidates.append({'start': start_idx + 1, **selected})
        else:
            selected = None

        trials.append({
            'start': start_idx + 1,
            'selected_stage': selected['method'] if selected else None,
            'stages': [_public_trial(c) for c in history],
        })

    if not candidates:
        raise RuntimeError('Every MAP initialization produced an invalid objective')

    # Require a passing solution at (numerically) the lowest objective found.
    # This prevents an apparently stationary but inferior local solution from
    # overriding a lower, not-yet-converged objective found in another start.
    min_objective = min(c['fun'] for c in candidates)
    near_global = [c for c in candidates
                   if c['fun'] <= min_objective + OBJECTIVE_TIE_TOL]
    successes = [c for c in near_global if c['success']]
    chosen = min(successes or near_global,
                 key=lambda c: (not c['success'], c['grad_inf']))
    passed = bool(chosen['success'])

    w_map, _ = unpack(chosen['x'], post.d, post.e_count)
    check = post.evaluate(w_map)
    return w_map, {
        'objective': float(chosen['fun']),
        'grad_inf': float(chosen['grad_inf']),
        'success': passed,
        'optimizer_success': bool(chosen['optimizer_success']),
        'optimizer_method': chosen['method'],
        'optimizer_message': chosen['message'],
        'selected_start': chosen['start'],
        'n_starts': n_starts,
        'n_successful': sum(bool(c['success']) for c in candidates),
        'grad_tol': float(grad_tol),
        'objective_tie_tol': OBJECTIVE_TIE_TOL,
        'lowest_objective_found': float(min_objective),
        'trials': trials,
        'runtime_sec': time.monotonic() - start_time,
        'score_W_fro': float(np.linalg.norm(check.score_lebesgue)),
    }


def load_existing_mean(samples_root, seed, n, condition):
    if samples_root is None:
        return None
    path = (Path(samples_root) / f'seed_{seed}' / f'n_{n}' /
            condition / 'posterior_samples.npz')
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as samples:
        if 'samples_by_chain' not in samples:
            raise KeyError(f'{path}: missing samples_by_chain')
        return np.mean(samples['samples_by_chain'], axis=(0, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output-dir', default='results_rebuttal/map_verified')
    parser.add_argument('--samples-root', help='Root of saved original posterior_samples.npz')
    parser.add_argument('--seeds', default='11')
    parser.add_argument('--sample-sizes', default='500')
    parser.add_argument('--families', default='sparse,orientation')
    parser.add_argument('--effects', default='1.0')
    parser.add_argument('--rho', type=float, default=0.5)
    parser.add_argument('--nu', type=float, default=5)
    parser.add_argument('--starts', type=int, default=3)
    parser.add_argument('--maxiter', type=int, default=1000)
    parser.add_argument('--grad-tol', type=float, default=1e-3)
    parser.add_argument('--strict', action='store_true',
                        help='Stop on a fit without optimizer success AND gradient < grad-tol')
    args = parser.parse_args()

    root = find_root(args.data_root)
    out = Path(args.output_dir).expanduser().resolve()
    sroot = (Path(args.samples_root).expanduser().resolve()
             if args.samples_root else root)
    rows = []
    baseline_cache = {}
    found = 0
    failed = 0
    for (seed, n, fam, effect), f0, f1 in cases(
        root, parse_ints(args.seeds), parse_ints(args.sample_sizes),
        parse_strings(args.families), parse_floats(args.effects)
    ):
        found += 1
        y0, t0, q0 = read_data(f0)
        y1, t1, q1 = read_data(f1)
        key = (seed, n)
        if key not in baseline_cache:
            baseline_cache[key] = fit_map(
                y0, args.rho, args.nu, args.starts, args.maxiter,
                seed * 1000 + n, grad_tol=args.grad_tol,
            )
        w0, d0 = baseline_cache[key]
        w1, d1 = fit_map(
            y1, args.rho, args.nu, args.starts, args.maxiter,
            seed * 1000 + n + int(effect * 100)
            + (0 if fam == 'sparse' else 999), grad_tol=args.grad_tol,
        )
        passed = bool(d0['success'] and d1['success'])
        if not passed:
            failed += 1

        row = dict(
            seed=seed, n=n, family=fam, effect=effect, method='BMWG_MAP',
            map_optimization_pass=passed,
            **measure(w0, w1, t0, t1, q0, q1, args.rho,
                      changed_edge=(5 if fam == 'sparse' else 4)),
        )
        rows.append(row)
        b0 = load_existing_mean(sroot, seed, n, 'condition_C0_baseline')
        cond = f'condition_{fam}_D{effect:.2f}'.replace('.', 'p')
        b1 = load_existing_mean(sroot, seed, n, cond)
        paired = b0 is not None and b1 is not None
        if paired:
            rows.append(dict(
                seed=seed, n=n, family=fam, effect=effect,
                method='BMWG_posterior_mean', map_optimization_pass=None,
                **measure(b0, b1, t0, t1, q0, q1, args.rho,
                          changed_edge=(5 if fam == 'sparse' else 4)),
            ))

        item = out / f'seed_{seed}' / f'n_{n}' / f'{fam}_D{effect:.2f}'
        item.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            item / 'map_weights.npz',
            W_map_baseline=w0, W_map_candidate=w1,
            W_true_baseline=t0, W_true_candidate=t1,
        )
        dump_json(item / 'optimization.json', {
            'baseline': d0, 'candidate': d1,
            'paired_posterior_samples_found': paired,
            'map_optimization_pass': passed,
        })
        save_records(out / 'per_condition.csv', rows)
        print(f'[MAP] seed={seed} n={n} {fam} D={effect:.2f} '
              f'gate={passed} baseline_grad={d0["grad_inf"]:.3g} '
              f'candidate_grad={d1["grad_inf"]:.3g} '
              f'compare_saved_posterior={paired}', flush=True)

        # Save diagnostics for this condition BEFORE stopping a strict run.
        if args.strict and not passed:
            raise RuntimeError(
                f'MAP optimization gate failed: seed={seed}, n={n}, '
                f'family={fam}, D={effect}. Details: {item / "optimization.json"}'
            )

    if not found:
        raise SystemExit('No matching datasets; check --data-root and filters.')
    print(f'Wrote {out / "per_condition.csv"} '
          f'({found} matched conditions, {failed} failing MAP gates)')
    if failed:
        raise SystemExit(f'{failed} matched conditions failed MAP convergence; '
                         'inspect optimization.json before reporting the results.')


if __name__ == '__main__':
    main()
