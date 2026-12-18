#!/usr/bin/env python3
"""Postprocess saved BMWG prior-sensitivity chains; NO MCMC is run.

The empirical product-posterior law for context comparison is approximated by
independently sampling one draw from each separately fitted context posterior.
For every paired draw, analyze d_AI(W_baseline, W_candidate) and sorted signed
log-generalized eigenvalues of (W_candidate, W_baseline).

90% equal-tailed descriptive posterior intervals are provided. They are NOT
frequentist confidence intervals, and are NOT the paper's null-calibrated
structural-change detection rule (which requires separate no-change fits).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def generalized_logs(a, b):
    """Log eigenvalues of Bv=lambda Av, sorted ascending; batched dxd SPD."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or a.shape[-1] != a.shape[-2]:
        raise ValueError(f'Incompatible SPD shapes: {a.shape}, {b.shape}')
    l = np.linalg.cholesky(a)
    x = np.linalg.solve(l, b)
    transformed = np.linalg.solve(l, np.swapaxes(x, -1, -2))
    transformed = np.swapaxes(transformed, -1, -2)
    transformed = 0.5 * (transformed + np.swapaxes(transformed, -1, -2))
    lam = np.linalg.eigvalsh(transformed)
    if not np.isfinite(lam).all() or np.any(lam <= 0):
        raise ValueError('Non-SPD generalized eigenvalues encountered')
    return np.log(lam)


def read_chain(path, edge):
    if not path.is_file():
        raise FileNotFoundError(f'Saved posterior samples missing: {path}')
    with np.load(path, allow_pickle=False) as z:
        if 'samples_by_chain' not in z:
            raise KeyError(f'{path} lacks samples_by_chain')
        samples = z['samples_by_chain']
    if samples.ndim != 5 or samples.shape[-1] != samples.shape[-2]:
        raise ValueError(f'{path}: expected [chain, draw, edge, d, d], got {samples.shape}')
    if edge < 0 or edge >= samples.shape[2]:
        raise ValueError(f'{path}: invalid changed-edge index {edge}')
    if not np.isfinite(samples).all():
        raise ValueError(f'{path}: contains nonfinite entries')
    return samples[:, :, edge, :, :].reshape(-1, samples.shape[-1], samples.shape[-1])


def read_true_edge(root, seed, n, condition, edge):
    path = root / f'seed_{seed}' / f'n_{n}' / condition / 'truth_and_data.npz'
    if not path.is_file():
        raise FileNotFoundError(f'Truth data missing: {path}')
    with np.load(path, allow_pickle=False) as z:
        return np.asarray(z['W_true'][edge], dtype=float)


def calc_one(row, root, prior_root, pairs, sign_tol):
    seed, n, family = int(row.seed), int(row.n), str(row.family)
    effect, nu = float(row.effect), float(row.nu)
    edge = int(row.changed_edge_index)
    sub = prior_root / f'seed_{seed}' / f'n_{n}' / f'nu_{nu:g}'
    baseline = read_chain(sub / 'baseline' / 'posterior_samples.npz', edge)
    candidate = read_chain(sub / f'{family}_D{effect:.2f}' / 'posterior_samples.npz', edge)
    base_truth = read_true_edge(root, seed, n, 'condition_C0_baseline', edge)
    tag = f'{effect:.2f}'.replace('.', 'p')
    cand_truth = read_true_edge(root, seed, n, f'condition_{family}_D{tag}', edge)
    true_eta = generalized_logs(base_truth, cand_truth)
    true_distance = float(np.linalg.norm(true_eta))
    if abs(true_distance - float(row.true_changed_edge_airm)) > 1e-5:
        raise ValueError(f'Truth distance mismatch: seed={seed}, {family}, nu={nu}')

    # The posterior-mean distance is NOT the mean draw-pair distance.
    w0_mean = np.mean(baseline, axis=0)
    w1_mean = np.mean(candidate, axis=0)
    mean_matrix_distance = float(np.linalg.norm(generalized_logs(w0_mean, w1_mean)))
    if abs(mean_matrix_distance - float(row.changed_edge_airm)) > 2e-5:
        raise ValueError(f'Posterior-mean AIRM mismatch: seed={seed}, {family}, nu={nu}, '
                         f'{mean_matrix_distance} versus {row.changed_edge_airm}')

    count = min(pairs, len(baseline), len(candidate))
    family_index = 0 if family == 'sparse' else (1 if family == 'orientation' else 2)
    rng = np.random.default_rng(np.random.SeedSequence(
        [20261107, seed, n, family_index, round(effect * 100), round(nu * 100)]
    ))
    # Independent random pairings approximate the product of fitted posteriors.
    i0 = rng.choice(len(baseline), size=count, replace=False)
    i1 = rng.choice(len(candidate), size=count, replace=False)
    eta = generalized_logs(baseline[i0], candidate[i1])
    distance = np.linalg.norm(eta, axis=1)
    q05, q50, q95 = np.quantile(distance, [0.05, 0.50, 0.95])
    shared = dict(seed=seed, n=n, family=family, effect=effect, nu=nu,
                  edge=edge, posterior_pairs=count, true_airm=true_distance,
                  posterior_mean_matrix_airm=mean_matrix_distance)
    per_dist = dict(**shared, draw_distance_mean=float(np.mean(distance)),
                    draw_distance_sd=float(np.std(distance, ddof=1)),
                    draw_distance_q05=float(q05), draw_distance_median=float(q50),
                    draw_distance_q95=float(q95), draw_distance_90_width=float(q95 - q05))

    signed = []
    for k in range(eta.shape[-1]):
        values = eta[:, k]
        lo, md, hi = np.quantile(values, [0.05, 0.50, 0.95])
        true = float(true_eta[k])
        nonzero = bool(abs(true) > sign_tol)
        signed.append(dict(**shared, mode=k + 1, true_eta=true,
                           true_sign_informative=nonzero,
                           eta_mean=float(np.mean(values)), eta_q05=float(lo),
                           eta_median=float(md), eta_q95=float(hi),
                           eta_90_width=float(hi-lo),
                           p_strengthening=float(np.mean(values > 0)),
                           p_weakening=float(np.mean(values < 0)),
                           p_true_sign=(float(np.mean(np.sign(values) == np.sign(true)))
                                        if nonzero else np.nan),
                           interval90_excludes_zero=bool(lo > 0 or hi < 0)))
    return per_dist, signed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prior-root', default='results_rebuttal/prior_full')
    p.add_argument('--data-root', required=True)
    p.add_argument('--output-dir', default=None,
                   help='Default: PRIOR_ROOT/uncertainty_analysis')
    p.add_argument('--pairs', type=int, default=8000,
                   help='Independent baseline-candidate draw pairings per fit (max available)')
    p.add_argument('--sign-tol', type=float, default=0.05,
                   help='Do not score sign recovery for nearly zero true log-eigenvalues')
    args = p.parse_args()
    if args.pairs < 100 or args.sign_tol < 0:
        p.error('--pairs must be >=100 and --sign-tol nonnegative')
    prior_root = Path(args.prior_root).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    output = (Path(args.output_dir).expanduser().resolve() if args.output_dir else
              prior_root / 'uncertainty_analysis')
    csv_path = prior_root / 'per_condition.csv'
    if not csv_path.is_file():
        raise FileNotFoundError(f'Prior-sensitivity summary missing: {csv_path}')
    df = pd.read_csv(csv_path)
    if len(df) == 0:
        raise ValueError('No prior-sensitivity conditions found')
    if not df['both_gate_pass'].fillna(False).astype(bool).all():
        raise RuntimeError('Some prior fits did not pass diagnostics; inspect those fits first')
    keys = ['seed','n','family','effect','nu']
    if df.duplicated(keys).any():
        raise ValueError('Duplicate condition-prior rows in per_condition.csv')

    distances, direction_rows = [], []
    for row in df.itertuples(index=False):
        r, ds = calc_one(row, data_root, prior_root, args.pairs, args.sign_tol)
        distances.append(r)
        direction_rows.extend(ds)
        print(f"[CHECK] seed={r['seed']} {r['family']} nu={r['nu']:g}: "
              f"median draw AIRM={r['draw_distance_median']:.3f}; "
              f"90% interval=[{r['draw_distance_q05']:.3f}, {r['draw_distance_q95']:.3f}]",
              flush=True)
    output.mkdir(parents=True, exist_ok=True)
    dd = pd.DataFrame(distances)
    dr = pd.DataFrame(direction_rows)
    dd.to_csv(output / 'draw_distance_by_condition.csv', index=False)
    dr.to_csv(output / 'signed_directions_by_condition.csv', index=False)

    summaries = (dd.groupby(['family','nu'], sort=True)
                   .agg(n_seeds=('seed','nunique'),
                        mean_draw_median=('draw_distance_median','mean'),
                        sd_draw_median=('draw_distance_median','std'),
                        mean_90_width=('draw_distance_90_width','mean'),
                        sd_90_width=('draw_distance_90_width','std'),
                        mean_posterior_mean_AIRM=('posterior_mean_matrix_airm','mean'))
                   .reset_index())
    summaries.to_csv(output / 'draw_distance_by_prior.csv', index=False)

    # Directions with nonnegligible true η only; keep mode index and seed structure.
    informative = dr[dr['true_sign_informative']].copy()
    direction_summary = (informative.groupby(['family','nu','mode'], sort=True)
                         .agg(n_seeds=('seed','nunique'),
                              mean_p_true_sign=('p_true_sign','mean'),
                              sd_p_true_sign=('p_true_sign','std'),
                              fraction_90_excludes_zero=('interval90_excludes_zero','mean'),
                              mean_90_width=('eta_90_width','mean'))
                         .reset_index())
    direction_summary.to_csv(output / 'signed_directions_by_prior.csv', index=False)

    def fmt_sd(mu, sd):
        if not np.isfinite(sd):
            return f"{mu:.3f}"
        return f"{mu:.3f} $\\pm$ {sd:.3f}"

    # Manuscript-ready table for the new draw-level AIRM uncertainty check.
    tex = [r"\begin{table}[t]", r"\centering\small",
           r"\caption{Wishart prior sensitivity of the changed-edge posterior draw-pair AIRM distance at $n=500$ and $D^\star=1$. Entries are means $\pm$ standard deviations across five generating seeds. The last column is the average width of the equal-tailed 90\% posterior interval. Distances between posterior means and posterior draw-pair distances are distinct quantities.}",
           r"\label{tab:bmwg-prior-draw-uncertainty}",
           r"\begin{tabular}{lrrrr}", r"\hline",
           r"Change & $\nu$ & $d_{\rm AI}(\bar W_0,\bar W_1)$ & Median draw distance & 90\% width \\",
           r"\hline"]
    for r in summaries.itertuples(index=False):
        tex.append(f"{r.family.capitalize()} & {r.nu:g} & {r.mean_posterior_mean_AIRM:.3f} & "
                   f"{fmt_sd(r.mean_draw_median, r.sd_draw_median)} & "
                   f"{fmt_sd(r.mean_90_width, r.sd_90_width)} " + r"\\")
    tex += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (output / 'prior_draw_uncertainty_table.tex').write_text('\n'.join(tex) + '\n')

    tex2 = [r"\begin{table}[t]", r"\centering\small",
            r"\caption{Prior sensitivity of ordered signed log-generalized eigenvalues for modes whose true $|\eta_k|>0.05$. Sign agreement is the mean posterior probability of the true nonzero sign, averaged across the indicated independent generating seeds. Excludes zero is the fraction of seed-specific equal-tailed 90\% intervals that exclude zero.}",
            r"\label{tab:bmwg-prior-sign-uncertainty}",
            r"\begin{tabular}{lrrrrr}", r"\hline",
            r"Change & $\nu$ & Mode & Seeds & Sign agreement & Excludes zero \\",
            r"\hline"]
    for r in direction_summary.itertuples(index=False):
        tex2.append(f"{r.family.capitalize()} & {r.nu:g} & {r.mode} & {r.n_seeds} & "
                    f"{r.mean_p_true_sign:.3f} & {r.fraction_90_excludes_zero:.3f} " + r"\\")
    tex2 += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (output / 'prior_signed_uncertainty_table.tex').write_text('\n'.join(tex2) + '\n')
    (output / 'analysis_config.json').write_text(json.dumps({
        'source_csv': str(csv_path), 'prior_root': str(prior_root),
        'data_root': str(data_root), 'pairs_max': args.pairs,
        'sign_tolerance': args.sign_tol, 'independent_pairing': True,
        'credible_interval': 'equal-tailed 90%',
        'detection_rule_evaluated': False,
        'caveat': 'Needs separately refitted null-repeat posteriors per nu to assess R_e(c).'
    }, indent=2))
    print(f'Wrote {len(dd)} draw-distance and {len(dr)} signed-direction rows under {output}')
    print('This is a posterior uncertainty description, not a null-calibrated change-detection test.')


if __name__ == '__main__':
    main()
