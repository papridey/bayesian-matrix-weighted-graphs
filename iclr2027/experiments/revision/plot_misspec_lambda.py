#!/usr/bin/env python3
"""Log-log figure: lambda_min(W_e) on the repulsive edge versus n.

Reads summary_map.csv and summary_posterior.csv written by
run_bmwg_misspecification.py and draws, on log-log axes, the mean MAP
lambda_min (mild and severe repulsion), the mean posterior median
(severe), and a 1/n reference line. Usage:

    python3 plot_misspec_lambda.py results_rebuttal/misspecification/paper
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "results_rebuttal/misspecification/paper")
m = pd.read_csv(folder / "summary_map.csv")
p = pd.read_csv(folder / "summary_posterior.csv")

fig, ax = plt.subplots(figsize=(3.6, 2.7))
for scn, mk, lab in (("S2_rep_mild", "s", "MAP, mild"),
                     ("S2_rep_severe", "^", "MAP, severe")):
    g = m[m.scenario == scn].sort_values("n")
    ax.plot(g.n, g.mean_lambda_min_map_target_edge, marker=mk, label=lab)
g = p[p.scenario == "S2_rep_severe"].sort_values("n")
ax.plot(g.n, g.lambda_min_post_median, marker="o", ls="--",
        label="posterior median, severe")
ref = m[m.scenario == "S2_rep_mild"].sort_values("n")
n0, y0 = ref.n.iloc[0], ref.mean_lambda_min_map_target_edge.iloc[0]
ax.plot(ref.n, y0 * n0 / ref.n, color="gray", ls=":", label=r"$\propto 1/n$")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks(sorted(m.n.unique()))
ax.set_xticklabels([str(int(v)) for v in sorted(m.n.unique())])
ax.minorticks_off()
ax.set_xlabel(r"sample size $n$")
ax.set_ylabel(r"$\lambda_{\min}(W_e)$, repulsive edge")
ax.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(folder / "lambda_min_repulsive_edge_loglog.pdf")
fig.savefig(folder / "lambda_min_repulsive_edge_loglog.png", dpi=200)
print("Saved", folder / "lambda_min_repulsive_edge_loglog.pdf")
