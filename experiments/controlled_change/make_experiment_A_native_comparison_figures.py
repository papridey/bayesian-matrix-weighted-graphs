"""
make_experiment_A_native_comparison_figures.py

Final figure generator for the native-method comparison attached to
Experiment A.

Save under:
    experiments/controlled_change/make_experiment_A_native_comparison_figures.py

It reads the frozen paper-profile outputs and writes publication-ready PDF/PNG
figures to:
    results/experiment_A/native_competitor_comparison/paper/figures/

Main-paper candidates:
    figA1_q1_recovery_sparse_D1.pdf
    figA2_q1_recovery_orientation_D1.pdf
    figA3_orientation_axis_error_n1000.pdf

Appendix candidates:
    figA4_deltaQ_sparse_n1000.pdf
    figA5_deltaQ_orientation_n1000.pdf
    figA6_localization_sparse_D1.pdf
    figA7_localization_orientation_D1.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_REPO = Path(
    "/Users/papridey/Documents/UCSC/ICLR_2027/"
    "gene_module_posterior_geometry"
)

PROPOSED = "proposed_matrix_graph_ConeMALA"
FGL = "DWW14_fused_joint_graphical_lasso"
PSV = "PSV15_multiGGM_gwishart"
CPC = "Flury84_common_principal_components"

METHOD_LABELS = {
    PROPOSED: "BMVG",
    FGL: "DWW14 FGL",
    PSV: "PSV15 multiGGM",
    CPC: "Flury84 CPC",
}

MARKERS = {
    PROPOSED: "o",
    FGL: "s",
    PSV: "^",
    CPC: "D",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def mean_sd(df: pd.DataFrame, group_cols, value_col):
    out = (
        df.groupby(group_cols, as_index=False)[value_col]
        .agg(["mean", "std"])
        .reset_index()
    )
    return out


def finish(fig, ax, outbase: Path, dpi: int):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.20)
    fig.tight_layout()
    fig.savefig(outbase.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(outbase.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_q1_recovery(global_all, family, outdir, dpi):
    d = global_all[
        (global_all["family"] == family)
        & np.isclose(global_all["effect"], 1.0)
    ].copy()

    fig, ax = plt.subplots(figsize=(5.0, 3.5))

    for method in [PROPOSED, FGL, PSV]:
        g = mean_sd(
            d[d["method"] == method],
            ["n"],
            "q1_rel_fro",
        )
        ax.errorbar(
            g["n"],
            g["mean"],
            yerr=g["std"],
            marker=MARKERS[method],
            linewidth=1.6,
            capsize=3,
            label=METHOD_LABELS[method],
        )

    ax.set_xlabel(r"Sample size $n$")
    ax.set_ylabel(r"Relative error of $\widehat Q_1$")
    ax.set_xticks([200, 500, 1000])
    ax.legend(frameon=False)

    finish(
        fig,
        ax,
        outdir / f"figA_q1_recovery_{family}_D1",
        dpi,
    )


def plot_delta_q(global_all, family, outdir, dpi):
    d = global_all[
        (global_all["family"] == family)
        & (global_all["n"] == 1000)
    ].copy()

    fig, ax = plt.subplots(figsize=(5.0, 3.5))

    for method in [PROPOSED, FGL, PSV]:
        g = mean_sd(
            d[d["method"] == method],
            ["effect"],
            "delta_q_rel_fro",
        )
        ax.errorbar(
            g["effect"],
            g["mean"],
            yerr=g["std"],
            marker=MARKERS[method],
            linewidth=1.6,
            capsize=3,
            label=METHOD_LABELS[method],
        )

    ax.set_xlabel(r"Planted deformation $D^\star$")
    ax.set_ylabel(r"Relative error of $\widehat{\Delta Q}$")
    ax.set_xticks([0.50, 0.75, 1.00, 1.50])
    ax.legend(frameon=False)

    finish(
        fig,
        ax,
        outdir / f"figA_deltaQ_{family}_n1000",
        dpi,
    )


def plot_orientation_axis_error(cpc, outdir, dpi):
    d = cpc[
        (cpc["family"] == "orientation")
        & (cpc["n"] == 1000)
    ].copy()

    fig, ax = plt.subplots(figsize=(5.0, 3.5))

    for method in [PROPOSED, CPC]:
        g = mean_sd(
            d[d["method"] == method],
            ["effect"],
            "axis_rotation_abs_error_deg",
        )
        ax.errorbar(
            g["effect"],
            g["mean"],
            yerr=g["std"],
            marker=MARKERS[method],
            linewidth=1.6,
            capsize=3,
            label=METHOD_LABELS[method],
        )

    ax.set_xlabel(r"Planted deformation $D^\star$")
    ax.set_ylabel("Leading-axis error (degrees)")
    ax.set_xticks([0.50, 0.75, 1.00, 1.50])
    ax.legend(frameon=False)

    finish(
        fig,
        ax,
        outdir / "figA_orientation_axis_error_n1000",
        dpi,
    )


def plot_localization(loc_fgl, loc_psv, family, outdir, dpi):
    # Native candidate sets are intentionally retained:
    # proposed = fixed six-edge scaffold;
    # FGL/PSV15 = all ten module pairs.
    a = loc_fgl[
        (loc_fgl["family"] == family)
        & np.isclose(loc_fgl["effect"], 1.0)
        & (loc_fgl["method"] == PROPOSED)
        & (loc_fgl["scope"] == "known_6_edge_scaffold")
    ][["n", "seed", "auroc"]].copy()
    a["method"] = PROPOSED

    b = loc_fgl[
        (loc_fgl["family"] == family)
        & np.isclose(loc_fgl["effect"], 1.0)
        & (loc_fgl["method"] == FGL)
        & (loc_fgl["scope"] == "all_10_node_pairs")
    ][["n", "seed", "auroc"]].copy()
    b["method"] = FGL

    c = loc_psv[
        (loc_psv["family"] == family)
        & np.isclose(loc_psv["effect"], 1.0)
        & (loc_psv["score_type"] == "posterior_mean_deltaQ_block_fro")
    ][["n", "seed", "auroc"]].copy()
    c["method"] = PSV

    d = pd.concat([a, b, c], ignore_index=True)

    fig, ax = plt.subplots(figsize=(5.0, 3.5))

    for method in [PROPOSED, FGL, PSV]:
        g = mean_sd(
            d[d["method"] == method],
            ["n"],
            "auroc",
        )
        label = METHOD_LABELS[method]
        if method == PROPOSED:
            label += " (6-edge scaffold)"
        else:
            label += " (10 pairs)"

        ax.errorbar(
            g["n"],
            g["mean"],
            yerr=g["std"],
            marker=MARKERS[method],
            linewidth=1.6,
            capsize=3,
            label=label,
        )

    ax.set_xlabel(r"Sample size $n$")
    ax.set_ylabel("Changed-pair AUROC")
    ax.set_xticks([200, 500, 1000])
    ax.set_ylim(0.0, 1.05)
    ax.legend(frameon=False, fontsize=8)

    finish(
        fig,
        ax,
        outdir / f"figA_localization_{family}_D1",
        dpi,
    )


def main():
    args = parse_args()
    repo = args.repo_root.resolve()

    base = (
        repo
        / "results"
        / "experiment_A"
        / "native_competitor_comparison"
        / "paper"
    )
    psv_dir = base / "PSV15_multiGGM"
    outdir = base / "figures"
    outdir.mkdir(parents=True, exist_ok=True)

    fgl = pd.read_csv(
        base / "global_precision_DWW14_vs_proposed.csv"
    )
    cpc = pd.read_csv(
        base / "directional_Flury84_vs_proposed.csv"
    )
    loc_fgl = pd.read_csv(
        base / "localization_DWW14_vs_proposed.csv"
    )
    psv = pd.read_csv(
        psv_dir / "global_precision_PSV15.csv"
    )
    loc_psv = pd.read_csv(
        psv_dir / "localization_PSV15.csv"
    )

    # Proposed rows in the FGL file are the exact saved Experiment A posterior.
    global_all = pd.concat(
        [
            fgl,
            psv,
        ],
        ignore_index=True,
        sort=False,
    )

    # Remove duplicate proposed rows if the input layout changes later.
    global_all = global_all.drop_duplicates(
        subset=["family", "effect", "seed", "n", "method"]
    )

    plot_q1_recovery(global_all, "sparse", outdir, args.dpi)
    plot_q1_recovery(global_all, "orientation", outdir, args.dpi)

    plot_orientation_axis_error(cpc, outdir, args.dpi)

    plot_delta_q(global_all, "sparse", outdir, args.dpi)
    plot_delta_q(global_all, "orientation", outdir, args.dpi)

    plot_localization(
        loc_fgl,
        loc_psv,
        "sparse",
        outdir,
        args.dpi,
    )
    plot_localization(
        loc_fgl,
        loc_psv,
        "orientation",
        outdir,
        args.dpi,
    )

    print("Wrote figures to:")
    print(outdir)
    for path in sorted(outdir.glob("figA_*.pdf")):
        print(" -", path.name)


if __name__ == "__main__":
    main()
