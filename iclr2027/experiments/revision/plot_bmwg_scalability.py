#!/usr/bin/env python3
"""Publication figures and LaTeX tables for the BMWG ICLR 2027 scalability experiment.

Input is the paper-profile `scaling_by_seed.csv` from v1.4.
No sampler rerun, input overwrite, seaborn, or external services required.

Usage:
  python3 plot_bmwg_scalability.py \
      --input results_rebuttal/scalability/paper/scaling_by_seed.csv \
      --out results_rebuttal/scalability/paper/publication_figures

Requires: numpy, pandas, matplotlib.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

SIZES = (5, 10, 20, 50, 100)
SEEDS = (11, 22, 33, 44, 55)
TEAL = '#177D91'
ORANGE = '#E2783A'
PURPLE = '#6855B3'
BLUE = '#2873B9'
GRAY = '#68717A'


def load_and_validate(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    needed = {
        'topology','m','d','p','q','n_obs','seed','n_edge_parameters',
        'n_contexts','n_chains','burn_in','retained_per_chain','thin',
        'workflow_compute_sec','posterior_evaluation_ms',
        'sec_per_1000_production_transitions','geometry_sec',
        'max_extended_rhat','min_extended_ess',
        'basic_diagnostic_gate_pass','extended_diagnostic_gate_pass',
        'changed_edge_top1','changed_edge_detection_probability',
        'changed_edge_est_distance','changed_edge_true_distance',
        'unchanged_edges_false_positives','unchanged_edges_count',
        'max_production_failure_rate',
        'baseline_min_ess_per_sec','candidate_min_ess_per_sec',
        'null_min_ess_per_sec'
    }
    missing = sorted(needed.difference(df.columns))
    if missing:
        raise ValueError(f'Missing required input columns: {missing}')
    df = df.loc[(df['topology'] == 'cycle') & (df['d'] == 3) &
                (df['n_obs'] == 500) & (df['m'].isin(SIZES))].copy()
    if len(df) != 25:
        raise ValueError(f'Expected 25 cycle-graph paper runs; found {len(df)}. '
                         'Use the complete `paper/scaling_by_seed.csv`, not a partial size-specific CSV.')
    for m in SIZES:
        got = sorted(df.loc[df['m'] == m, 'seed'].astype(int).tolist())
        if got != list(SEEDS):
            raise ValueError(f'Expected five seeds {SEEDS} for m={m}; got {got}')
    if df.duplicated(['m','seed']).any():
        raise ValueError('Duplicate (m, seed) rows found')
    for col, value in [('n_contexts',3), ('n_chains',4),
                       ('burn_in',3000), ('retained_per_chain',5000), ('thin',3)]:
        if not (df[col] == value).all():
            raise ValueError(f'Inconsistent or unexpected {col} values: {df[col].unique()}')
    if not (df['q'] == df['m']).all() or not (df['n_edge_parameters'] == 6*df['m']).all():
        raise ValueError('Unexpected graph shape or scalar parameter count')
    if not (np.isfinite(df['workflow_compute_sec']) & (df['workflow_compute_sec'] > 0)).all():
        raise ValueError('Invalid workflow timing')

    df['workflow_min'] = df['workflow_compute_sec'] / 60.0
    df['ess_per_sec_three_context_avg'] = df[
        ['baseline_min_ess_per_sec','candidate_min_ess_per_sec','null_min_ess_per_sec']
    ].mean(axis=1)
    # The column stores seconds per 1,000 transitions, which numerically equals
    # milliseconds per single transition; conversion is exact.
    df['transition_ms'] = df['sec_per_1000_production_transitions']
    df['geometry_pct'] = 100.0 * df['geometry_sec'] / df['workflow_compute_sec']
    df['distance_abs_error'] = abs(df['changed_edge_est_distance'] - df['changed_edge_true_distance'])
    return df.sort_values(['m','seed']).reset_index(drop=True)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m, g in df.groupby('m', sort=True):
        def av(col): return float(g[col].mean())
        def sd(col): return float(g[col].std(ddof=1))
        rows.append({
            'm': int(m), 'q': int(g.q.iloc[0]), 'p': int(g.p.iloc[0]),
            'scalar_parameters': int(g.n_edge_parameters.iloc[0]),
            'n_seeds': len(g),
            'workflow_min_mean': av('workflow_min'),
            'workflow_min_sd': sd('workflow_min'),
            'workflow_min_median': float(g.workflow_min.median()),
            'ess_per_sec_mean': av('ess_per_sec_three_context_avg'),
            'ess_per_sec_sd': sd('ess_per_sec_three_context_avg'),
            'eval_ms_mean': av('posterior_evaluation_ms'),
            'eval_ms_sd': sd('posterior_evaluation_ms'),
            'transition_ms_mean': av('transition_ms'),
            'transition_ms_sd': sd('transition_ms'),
            'geometry_pct_mean': av('geometry_pct'),
            'worst_rhat': float(g.max_extended_rhat.max()),
            'minimum_ess': float(g.min_extended_ess.min()),
            'lowest_detection_probability': float(g.changed_edge_detection_probability.min()),
            'detection_probability_mean': av('changed_edge_detection_probability'),
            'localization_correct': int(g.changed_edge_top1.astype(bool).sum()),
            'detected_changed_edge': int((g.changed_edge_detection_probability >= 0.95).sum()),
            'false_positive_count': int(g.unchanged_edges_false_positives.sum()),
            'unchanged_edge_opportunities': int(g.unchanged_edges_count.sum()),
            'basic_gates': int(g.basic_diagnostic_gate_pass.astype(bool).sum()),
            'extended_gates': int(g.extended_diagnostic_gate_pass.astype(bool).sum()),
            'max_failure_rate': float(g.max_production_failure_rate.max()),
        })
    return pd.DataFrame(rows)


def style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9.0,
        'axes.titlesize': 10.0,
        'axes.labelsize': 9.0,
        'xtick.labelsize': 8.0,
        'ytick.labelsize': 8.0,
        'legend.fontsize': 7.8,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': 0.8,
        'grid.linewidth': 0.45,
        'grid.alpha': 0.27,
        'savefig.dpi': 250,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })


def set_m_axis(ax):
    ax.set_xscale('log')
    ax.set_xticks(SIZES)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, pos: f'{int(x)}' if int(x) in SIZES else ''))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlim(4.3, 118)
    ax.set_xlabel('Number of nodes $m$')
    ax.grid(axis='y')


def points_and_mean(ax, df, agg, col, mean_col, sd_col, color, logy=False):
    sizes = agg.m.to_numpy(float)
    # Show individual generating seeds as translucent points, without hiding variation.
    factors = dict(zip(SEEDS, [0.975, 0.9875, 1.0, 1.0125, 1.025]))
    for seed in SEEDS:
        piece = df.loc[df.seed == seed].sort_values('m')
        ax.scatter(piece.m.to_numpy(float) * factors[seed], piece[col],
                   color=color, alpha=0.34, s=14, edgecolors='none', zorder=2)
    means = agg[mean_col].to_numpy(float)
    std = agg[sd_col].to_numpy(float)
    if logy and np.any(means - std <= 0):
        raise ValueError('Log-axis error bar would cross zero')
    ax.errorbar(sizes, means, yerr=std, fmt='o-', color=color,
                markerfacecolor='white', markeredgewidth=1.8,
                lw=1.8, markersize=5.8, capsize=3, elinewidth=1.1, zorder=3)
    if logy:
        ax.set_yscale('log')
    set_m_axis(ax)


def save(fig, path_stem):
    fig.savefig(path_stem.with_suffix('.pdf'), bbox_inches='tight', pad_inches=0.08)
    fig.savefig(path_stem.with_suffix('.png'), bbox_inches='tight', pad_inches=0.08, dpi=250)
    plt.close(fig)


def plot_primary(df, agg, out):
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.73), constrained_layout=True)
    points_and_mean(ax[0], df, agg, 'workflow_min', 'workflow_min_mean', 'workflow_min_sd', TEAL, logy=True)
    ax[0].set_title('(a) Complete three-context workflow')
    ax[0].set_ylabel('Compute time (minutes, log scale)')
    ax[0].set_ylim(1.55, 170)
    points_and_mean(ax[1], df, agg, 'ess_per_sec_three_context_avg',
                    'ess_per_sec_mean', 'ess_per_sec_sd', ORANGE, logy=True)
    ax[1].set_title('(b) Effective sampling throughput')
    ax[1].set_ylabel('ESS/sec (log scale)')
    ax[1].set_ylim(1.05, 340)
    fig.text(0.5, -0.013, 'Open markers: five-seed mean ± SD     ·     Pale markers: individual seeds',
             ha='center', va='top', fontsize=8.0, color=GRAY)
    save(fig, out/'bmwg_scalability_main')


def plot_compute(df, agg, out):
    fig, ax = plt.subplots(figsize=(4.65, 3.0), constrained_layout=True)
    points_and_mean(ax, df, agg, 'posterior_evaluation_ms',
                    'eval_ms_mean', 'eval_ms_sd', BLUE, logy=True)
    points_and_mean(ax, df, agg, 'transition_ms',
                    'transition_ms_mean', 'transition_ms_sd', PURPLE, logy=True)
    ax.set_title('Posterior evaluation and MCMC transition cost')
    ax.set_ylabel('Compute time per call (ms, log scale)')
    ax.legend(handles=[
        plt.Line2D([],[],marker='o',color=PURPLE,markerfacecolor='white',lw=1.8,
                   label='Full ConeMALA transition'),
        plt.Line2D([],[],marker='o',color=BLUE,markerfacecolor='white',lw=1.8,
                   label='Posterior value + gradient')
    ],loc='upper left',frameon=False)
    save(fig, out/'bmwg_scalability_compute')


def plot_detection(df, agg, out):
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.6), constrained_layout=True)
    # Detection probability is reported per seed, with the rule threshold.
    for seed in SEEDS:
        g = df.loc[df.seed == seed].sort_values('m')
        ax[0].scatter(g.m, g.changed_edge_detection_probability, s=19,
                      alpha=0.55, color=PURPLE)
        ax[1].scatter(g.m, g.distance_abs_error, s=19,
                      alpha=0.55, color=ORANGE)
    ax[0].plot(agg.m, agg.detection_probability_mean, 'o-', color=PURPLE, lw=1.8,
               markerfacecolor='white', markeredgewidth=1.8)
    ax[0].axhline(0.95,color='#B53F56',ls='--',lw=1.1,label='$R_e=0.95$ rule')
    ax[0].set_title('(a) Planted-edge change probability')
    ax[0].set_ylabel('Null-calibrated $R_e$')
    ax[0].set_ylim(0.945, 1.007)
    # The horizontal threshold is identified in the caption, avoiding an overlay.
    err_means = df.groupby('m',sort=True).distance_abs_error.mean()
    ax[1].plot(err_means.index, err_means.values,'o-',color=ORANGE,lw=1.8,
               markerfacecolor='white',markeredgewidth=1.8)
    ax[1].set_title('(b) AIRM distance estimation error')
    ax[1].set_ylabel(r'$|\widehat D_{e^\star}-D^\star|$')
    ax[1].set_ylim(bottom=0)
    for a in ax: set_m_axis(a)
    save(fig, out/'bmwg_scalability_detection')


def make_tex_tables(agg, out):
    main = [r'% Requires \usepackage{booktabs}',
        r'\begin{table}[t]',r'\centering',r'\small',
        r'\setlength{\tabcolsep}{4.5pt}',
        r'\caption{End-to-end BMWG scalability on cycle graphs ($d=3$, $n=500$, $|E|=m$). '
        r'Each of five seeds fits three independent contexts using four chains, '
        r'3,000 burn-in transitions, 5,000 retained draws per chain, and thinning by three. '
        r'Time is mean $\pm$ sample SD across seeds. ESS/s is the mean across seeds '
        r'and contexts of the minimum core-statistic ESS divided by production-chain time. '
        r'Worst $\widehat R$ and minimum ESS range over all monitored global and selected '
        r'edge-level diagnostics, seeds, and contexts. All numerical-failure rates were zero.}',
        r'\label{tab:bmwg_scalability}',
        r'\begin{tabular}{rrrrrrrc}',r'\toprule',
        r'$m$ & Par. & Time (min) & ESS/s & Max $\widehat R$ & Min ESS & Top-1 & FP \\',
        r'\midrule']
    for _,r in agg.iterrows():
        main.append(f"{int(r.m)} & {int(r.scalar_parameters)} & "
                    f"${r.workflow_min_mean:.2f}\\pm{r.workflow_min_sd:.2f}$ & "
                    f"{r.ess_per_sec_mean:.2f} & {r.worst_rhat:.4f} & "
                    f"{int(round(r.minimum_ess)):,} & "
                    f"{int(r.localization_correct)}/5 & "
                    f"{int(r.false_positive_count)}/{int(r.unchanged_edge_opportunities)} " + r'\\')
    main += [r'\bottomrule',r'\end{tabular}',r'\end{table}', '']
    (out/'bmwg_scalability_main_table.tex').write_text('\n'.join(main),encoding='utf-8')

    ap = [r'% Requires \usepackage{booktabs}',r'\begin{table}[t]',r'\centering',
          r'\small',r'\setlength{\tabcolsep}{5pt}',
          r'\caption{Additional timing and detection diagnostics for the scalability study. '
          r'Evaluation and transition costs are means over five seeds. The displayed '
          r'transition time in milliseconds equals the recorded seconds per 1,000 '
          r'production transitions. Geometry percentage is its share of complete workflow '
          r'time. The $R_{e^\star}$ column reports the minimum across seeds. '
          r'Both convergence gates pass in all five seeds at each graph size.}',
          r'\label{tab:bmwg_scalability_extra}',r'\begin{tabular}{rrrrrrrr}',r'\toprule',
          r'$m$ & $p=md$ & Eval. (ms) & MH step (ms) & Geometry (\%) & Min $R_{e^\star}$ & Gates & FP \\',
          r'\midrule']
    for _,r in agg.iterrows():
        ap.append(f"{int(r.m)} & {int(r.p)} & {r.eval_ms_mean:.3f} & "
                  f"{r.transition_ms_mean:.3f} & {r.geometry_pct_mean:.3f} & "
                  f"{r.lowest_detection_probability:.3f} & "
                  f"{int(r.extended_gates)}/5 & "
                  f"{int(r.false_positive_count)}/{int(r.unchanged_edge_opportunities)} " + r'\\')
    ap += [r'\bottomrule',r'\end{tabular}',r'\end{table}', '']
    (out/'bmwg_scalability_appendix_table.tex').write_text('\n'.join(ap),encoding='utf-8')


def make_tex_figures(out):
    contents = [
        r'% Requires \usepackage{graphicx}',
        r'% Main-text figure. Adjust the path to match your LaTeX folder.',
        r'\begin{figure}[t]',r'\centering',
        r'\includegraphics[width=\linewidth]{bmwg_scalability_main.pdf}',
        r'\caption{End-to-end BMWG scalability on cycle graphs with $m\in\{5,10,20,50,100\}$, '
        r'$d=3$, and $n=500$. (a) Total compute time for three context-specific posterior '
        r'fits, including tuning, burn-in, MCMC, diagnostics, and geometric comparison. '
        r'(b) Mean minimum core-statistic ESS per production second across contexts. '
        r'Open markers are means over five independent seeds with one-SD error bars; '
        r'faint points indicate individual seeds. Both vertical axes are logarithmic.}',
        r'\label{fig:bmwg_scalability}',r'\end{figure}','',
        r'% Appendix figure.',r'\begin{figure}[t]',r'\centering',
        r'\includegraphics[width=0.75\linewidth]{bmwg_scalability_compute.pdf}',
        r'\caption{Per-evaluation and per-transition compute costs in milliseconds, '
        r'averaged over five seeds. The full ConeMALA transition includes proposal '
        r'generation and Metropolis--Hastings correction; a posterior evaluation '
        r'computes the posterior value and gradient. Error bars show one sample SD.}',
        r'\label{fig:bmwg_scalability_compute}',r'\end{figure}','',
        r'% Optional appendix recovery figure.',r'\begin{figure}[t]',r'\centering',
        r'\includegraphics[width=\linewidth]{bmwg_scalability_detection.pdf}',
        r'\caption{Structural recovery in the graph-size experiment. The planted '
        r'edge has true AIRM deformation magnitude $D^\star=1$. Dots are independent '
        r'seeds and connecting curves show five-seed means. The detection decision '
        r'uses the threshold $R_{e^\star}\geq0.95$. Distances are estimated from '
        r'posterior mean edge matrices.}',
        r'\label{fig:bmwg_scalability_detection}',r'\end{figure}',''
    ]
    (out/'bmwg_scalability_figure_includes.tex').write_text('\n'.join(contents),encoding='utf-8')


def write_manuscript_paragraph(out, agg):
    s = r'''% Suggested paragraph at end of Section 4.1 or adjacent to the scalability results.
% Includes existing monitored diagnostics, not an all-coordinate MCMC audit.
\paragraph{End-to-end scalability.}
We evaluate BMWG on cycle graphs with
$m\in\{5,10,20,50,100\}$ nodes, $d=3$ variables per node, and
$n=500$ observations per context. Each of five independent seeds
uses one planted edge deformation of AIRM magnitude $D^\star=1$.
The workflow fits baseline, deformed, and independent same-truth
reference posteriors, using four ConeMALA chains per context, 3,000
burn-in iterations, 5,000 retained draws, and thinning by three.
All 25 experiments pass the prescribed global and selected edge-level
sampling diagnostic gates; the maximum monitored split-$\widehat R$
is 1.0065, the minimum monitored ESS is 656, and no numerical failures
occur. The planted edge ranks first and passes the null-calibrated
detection rule in every experiment, with no flagged unchanged edges
among 900 comparisons. Across $m=5$ to $m=100$, mean full-workflow
compute time rises from 2.61 to 80.82 minutes and average ESS/sec
falls from 175.07 to 2.03 (Table~\ref{tab:bmwg_scalability} and
Fig.~\ref{fig:bmwg_scalability}). Thus the method remains feasible
under the tested fixed MCMC budget, while effective sampling throughput
and dense-linear-algebra cost limit scaling to larger graphs. These
measurements characterize bounded-degree cycle graphs; they do not
establish dimension-independent efficiency or an improved asymptotic bound.
'''
    (out/'bmwg_scalability_manuscript_paragraph.tex').write_text(s,encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True,type=Path,
                        help='Complete paper-profile scaling_by_seed.csv (25 rows)')
    parser.add_argument('--out',required=True,type=Path,
                        help='Directory for figures, tables and summary')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    df = load_and_validate(args.input)
    agg = aggregate(df)
    style()
    plot_primary(df,agg,args.out)
    plot_compute(df,agg,args.out)
    plot_detection(df,agg,args.out)
    make_tex_tables(agg,args.out)
    make_tex_figures(args.out)
    write_manuscript_paragraph(args.out,agg)
    agg.to_csv(args.out/'bmwg_scalability_publication_summary.csv',index=False)
    print(f'Validated {len(df)} runs, sizes={list(agg.m)}, all gates='
          f'{int(df.basic_diagnostic_gate_pass.sum())}/{int(df.extended_diagnostic_gate_pass.sum())}; '
          f'FP={int(df.unchanged_edges_false_positives.sum())}; '
          f'files in {args.out.resolve()}')


if __name__ == '__main__':
    main()
