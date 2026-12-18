#!/usr/bin/env python3
"""
make_experiment_A_native_comparison_figures.py

Publication figure generator for the native-method comparison in Experiment A.

Run from the anonymous repository root:

    python3 -u \
    experiments/controlled_change/make_experiment_A_native_comparison_figures.py \
        --repo-root "$(pwd)" \
        --dpi 600

Expected input directory:

    results/experiment_A/native_competitor_comparison/paper/

Expected PSV15 results:

    results/experiment_A/native_competitor_comparison/paper/
        PSV15_multiGGM/
            global_precision_PSV15.csv
            localization_PSV15.csv

Outputs are written to:

    results/experiment_A/native_competitor_comparison/paper/figures/

Individual figures:
    figA_q1_recovery_sparse_D1.pdf
    figA_q1_recovery_orientation_D1.pdf
    figA_deltaQ_sparse_n1000.pdf
    figA_deltaQ_orientation_n1000.pdf
    figA_orientation_axis_error_n1000.pdf
    figA_localization_sparse_D1.pdf
    figA_localization_orientation_D1.pdf

Recommended two-panel paper figure:
    figA_orientation_global_local_n1000.pdf
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# Repository / plotting configuration
# =============================================================================

THIS_FILE = Path(__file__).resolve()
DEFAULT_REPO = THIS_FILE.parents[2]

PROPOSED = "proposed_matrix_graph_ConeMALA"
FGL = "DWW14_fused_joint_graphical_lasso"
PSV = "PSV15_multiGGM_gwishart"
CPC = "Flury84_common_principal_components"

METHOD_LABELS = {
    PROPOSED: "BMWG",
    FGL: "FGL",
    PSV: "multi-GGM",
    CPC: "CPC",
}

MARKERS = {
    PROPOSED: "o",
    FGL: "s",
    PSV: "^",
    CPC: "D",
}


BASE_FONT = 12
LABEL_FONT = 13
TICK_FONT = 11
LEGEND_FONT = 10

plt.rcParams.update(
    {
        "font.size": BASE_FONT,
        "axes.labelsize": LABEL_FONT,
        "xtick.labelsize": TICK_FONT,
        "ytick.labelsize": TICK_FONT,
        "legend.fontsize": LEGEND_FONT,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


# =============================================================================
# Helpers
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO,
        help="Repository root.",
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=600,
        help="PNG resolution.",
    )

    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Required native-comparison result file not found:\n{path}"
        )


def mean_sd(
    df: pd.DataFrame,
    group_cols,
    value_col: str,
) -> pd.DataFrame:

    if df.empty:
        return pd.DataFrame(
            columns=[
                *group_cols,
                "mean",
                "std",
            ]
        )

    return (
        df.groupby(
            group_cols,
            as_index=False,
        )
        .agg(
            mean=(value_col, "mean"),
            std=(value_col, "std"),
        )
    )


def save_figure(
    fig: plt.Figure,
    outbase: Path,
    dpi: int,
    *,
    left: float | None = None,
    right: float | None = None,
    bottom: float | None = None,
    top: float | None = None,
) -> None:
    """
    Save publication PDF, 600-dpi PNG, and editable Matplotlib .fig.

    Optional margins are applied after tight_layout so axis labels are
    not clipped.
    """

    outbase.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.tight_layout()

    adjust = {}

    if left is not None:
        adjust["left"] = left

    if right is not None:
        adjust["right"] = right

    if bottom is not None:
        adjust["bottom"] = bottom

    if top is not None:
        adjust["top"] = top

    if adjust:
        fig.subplots_adjust(**adjust)

    fig.savefig(
        outbase.with_suffix(".pdf"),
        bbox_inches="tight",
    )

    fig.savefig(
        outbase.with_suffix(".png"),
        dpi=dpi,
        bbox_inches="tight",
    )

    with outbase.with_suffix(".fig").open("wb") as handle:
        pickle.dump(
            fig,
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    plt.close(fig)


def style_axis(ax: plt.Axes) -> None:

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(
        alpha=0.18,
        linewidth=0.8,
    )

    ax.tick_params(
        axis="both",
        labelsize=TICK_FONT,
    )


# =============================================================================
# Q1 recovery
# =============================================================================

def plot_q1_recovery(
    global_all: pd.DataFrame,
    family: str,
    outdir: Path,
    dpi: int,
) -> None:

    d = global_all.loc[
        (global_all["family"] == family)
        & np.isclose(
            global_all["effect"],
            1.0,
        )
    ].copy()

    fig, ax = plt.subplots(
        figsize=(5.4, 3.8)
    )

    for method in [
        PROPOSED,
        FGL,
        PSV,
    ]:

        g = mean_sd(
            d.loc[
                d["method"] == method
            ],
            ["n"],
            "q1_rel_fro",
        )

        if g.empty:
            continue

        ax.errorbar(
            g["n"],
            g["mean"],
            yerr=g["std"],
            marker=MARKERS[method],
            linewidth=1.8,
            markersize=6,
            capsize=3,
            label=METHOD_LABELS[method],
        )

    ax.set_xlabel(
        r"Sample size $n$"
    )

    ax.set_ylabel(
        r"Relative error of $\widehat Q_1$"
    )

    ax.set_xticks(
        [200, 500, 1000]
    )

    style_axis(ax)

    ax.legend(
        frameon=False,
        fontsize=LEGEND_FONT,
    )

    save_figure(
        fig,
        outdir
        / f"figA_q1_recovery_{family}_D1",
        dpi,
        left=0.18,
        right=0.98,
        bottom=0.18,
        top=0.97,
    )


# =============================================================================
# Global Delta-Q recovery
# =============================================================================

def plot_delta_q(
    global_all: pd.DataFrame,
    family: str,
    outdir: Path,
    dpi: int,
) -> None:

    d = global_all.loc[
        (global_all["family"] == family)
        & (global_all["n"] == 1000)
    ].copy()

    fig, ax = plt.subplots(
        figsize=(5.4, 3.8)
    )

    for method in [
        PROPOSED,
        FGL,
        PSV,
    ]:

        g = mean_sd(
            d.loc[
                d["method"] == method
            ],
            ["effect"],
            "delta_q_rel_fro",
        )

        if g.empty:
            continue

        ax.errorbar(
            g["effect"],
            g["mean"],
            yerr=g["std"],
            marker=MARKERS[method],
            linewidth=1.8,
            markersize=6,
            capsize=3,
            label=METHOD_LABELS[method],
        )

    ax.set_xlabel(
        r"Target AIRM deformation $D^\star$"
    )

    ax.set_ylabel(
        r"Relative error of $\widehat{\Delta Q}$"
    )

    ax.set_xticks(
        [0.50, 0.75, 1.00, 1.50]
    )

    style_axis(ax)

    ax.legend(
        frameon=False,
        fontsize=LEGEND_FONT,
    )

    save_figure(
        fig,
        outdir
        / f"figA_deltaQ_{family}_n1000",
        dpi,
        left=0.19,
        right=0.98,
        bottom=0.18,
        top=0.97,
    )


# =============================================================================
# CPC directional recovery
# =============================================================================

def plot_orientation_axis_error(
    cpc: pd.DataFrame,
    outdir: Path,
    dpi: int,
) -> None:

    d = cpc.loc[
        (cpc["family"] == "orientation")
        & (cpc["n"] == 1000)
    ].copy()

    fig, ax = plt.subplots(
        figsize=(5.5, 3.8)
    )

    for method in [
        PROPOSED,
        CPC,
    ]:

        g = mean_sd(
            d.loc[
                d["method"] == method
            ],
            ["effect"],
            "axis_rotation_abs_error_deg",
        )

        if g.empty:
            continue

        ax.errorbar(
            g["effect"],
            g["mean"],
            yerr=g["std"],
            marker=MARKERS[method],
            linewidth=1.8,
            markersize=6,
            capsize=3,
            label=METHOD_LABELS[method],
        )

    ax.set_xlabel(
        r"Target AIRM deformation $D^\star$"
    )

    ax.set_ylabel(
        "Leading-axis rotation error (deg.)",
        labelpad=5,
    )

    ax.set_xticks(
        [0.50, 0.75, 1.00, 1.50]
    )

    style_axis(ax)

    ax.legend(
        frameon=False,
        fontsize=LEGEND_FONT,
    )

    save_figure(
        fig,
        outdir
        / "figA_orientation_axis_error_n1000",
        dpi,
        left=0.22,
        right=0.98,
        bottom=0.18,
        top=0.97,
    )


# =============================================================================
# Localization
# =============================================================================

def plot_localization(
    loc_fgl: pd.DataFrame,
    loc_psv: pd.DataFrame,
    family: str,
    outdir: Path,
    dpi: int,
) -> None:

    # Native candidate sets are deliberately retained:
    # BMWG = fixed six-edge scaffold.
    # FGL / multi-GGM = all ten module pairs.

    a = loc_fgl.loc[
        (loc_fgl["family"] == family)
        & np.isclose(
            loc_fgl["effect"],
            1.0,
        )
        & (
            loc_fgl["method"]
            == PROPOSED
        )
        & (
            loc_fgl["scope"]
            == "known_6_edge_scaffold"
        ),
        [
            "n",
            "seed",
            "auroc",
        ],
    ].copy()

    a["method"] = PROPOSED

    b = loc_fgl.loc[
        (loc_fgl["family"] == family)
        & np.isclose(
            loc_fgl["effect"],
            1.0,
        )
        & (
            loc_fgl["method"]
            == FGL
        )
        & (
            loc_fgl["scope"]
            == "all_10_node_pairs"
        ),
        [
            "n",
            "seed",
            "auroc",
        ],
    ].copy()

    b["method"] = FGL

    c = loc_psv.loc[
        (loc_psv["family"] == family)
        & np.isclose(
            loc_psv["effect"],
            1.0,
        )
        & (
            loc_psv["score_type"]
            == "posterior_mean_deltaQ_block_fro"
        ),
        [
            "n",
            "seed",
            "auroc",
        ],
    ].copy()

    c["method"] = PSV

    d = pd.concat(
        [
            a,
            b,
            c,
        ],
        ignore_index=True,
    )

    fig, ax = plt.subplots(
        figsize=(5.4, 3.8)
    )

    for method in [
        PROPOSED,
        FGL,
        PSV,
    ]:

        g = mean_sd(
            d.loc[
                d["method"] == method
            ],
            ["n"],
            "auroc",
        )

        if g.empty:
            continue

        label = METHOD_LABELS[method]

        if method == PROPOSED:
            label += " (6 edges)"
        else:
            label += " (10 pairs)"

        ax.errorbar(
            g["n"],
            g["mean"],
            yerr=g["std"],
            marker=MARKERS[method],
            linewidth=1.8,
            markersize=6,
            capsize=3,
            label=label,
        )

    ax.set_xlabel(
        r"Sample size $n$"
    )

    ax.set_ylabel(
        "Changed-pair AUROC"
    )

    ax.set_xticks(
        [200, 500, 1000]
    )

    ax.set_ylim(
        0.0,
        1.05,
    )

    style_axis(ax)

    ax.legend(
        frameon=False,
        fontsize=9,
    )

    save_figure(
        fig,
        outdir
        / f"figA_localization_{family}_D1",
        dpi,
        left=0.18,
        right=0.98,
        bottom=0.18,
        top=0.97,
    )


# =============================================================================
# Recommended two-panel orientation figure
# =============================================================================

def plot_orientation_global_local(
    global_all: pd.DataFrame,
    cpc: pd.DataFrame,
    outdir: Path,
    dpi: int,
) -> None:

    # -------------------------------------------------------------------------
    # Panel (a): global Delta-Q recovery
    # -------------------------------------------------------------------------

    global_orientation = global_all.loc[
        (global_all["family"] == "orientation")
        & (global_all["n"] == 1000)
    ].copy()

    # -------------------------------------------------------------------------
    # Panel (b): local leading-axis recovery
    # -------------------------------------------------------------------------

    cpc_orientation = cpc.loc[
        (cpc["family"] == "orientation")
        & (cpc["n"] == 1000)
    ].copy()

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10.5, 4.0),
    )

    ax1, ax2 = axes

    # ---- Panel (a)
    for method in [
        PROPOSED,
        FGL,
        PSV,
    ]:

        g = mean_sd(
            global_orientation.loc[
                global_orientation["method"]
                == method
            ],
            ["effect"],
            "delta_q_rel_fro",
        )

        if g.empty:
            continue

        ax1.errorbar(
            g["effect"],
            g["mean"],
            yerr=g["std"],
            marker=MARKERS[method],
            linewidth=1.8,
            markersize=6,
            capsize=3,
            label=METHOD_LABELS[method],
        )

    ax1.set_xlabel(
        r"Target AIRM deformation $D^\star$"
    )

    ax1.set_ylabel(
        r"Relative error of $\widehat{\Delta Q}$"
    )

    ax1.set_xticks(
        [0.50, 0.75, 1.00, 1.50]
    )

    style_axis(ax1)

    ax1.legend(
        frameon=False,
        fontsize=9,
    )

    # ---- Panel (b)
    for method in [
        PROPOSED,
        CPC,
    ]:

        g = mean_sd(
            cpc_orientation.loc[
                cpc_orientation["method"]
                == method
            ],
            ["effect"],
            "axis_rotation_abs_error_deg",
        )

        if g.empty:
            continue

        ax2.errorbar(
            g["effect"],
            g["mean"],
            yerr=g["std"],
            marker=MARKERS[method],
            linewidth=1.8,
            markersize=6,
            capsize=3,
            label=METHOD_LABELS[method],
        )

    ax2.set_xlabel(
        r"Target AIRM deformation $D^\star$"
    )

    ax2.set_ylabel(
        "Leading-axis rotation error (deg.)",
        labelpad=5,
    )

    ax2.set_xticks(
        [0.50, 0.75, 1.00, 1.50]
    )

    style_axis(ax2)

    ax2.legend(
        frameon=False,
        fontsize=9,
    )

    # Small panel identifiers inside the figure.
    ax1.text(
        0.02,
        0.97,
        "(a)",
        transform=ax1.transAxes,
        ha="left",
        va="top",
        fontsize=12,
    )

    ax2.text(
        0.02,
        0.97,
        "(b)",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=12,
    )

    save_figure(
        fig,
        outdir
        / "figA_orientation_global_local_n1000",
        dpi,
        left=0.09,
        right=0.99,
        bottom=0.18,
        top=0.97,
    )


# =============================================================================
# Main
# =============================================================================

def main() -> None:

    args = parse_args()

    repo = (
        args.repo_root
        .expanduser()
        .resolve()
    )

    base = (
        repo
        / "results"
        / "experiment_A"
        / "native_competitor_comparison"
        / "paper"
    )

    psv_dir = (
        base
        / "PSV15_multiGGM"
    )

    outdir = (
        base
        / "figures"
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------------------------------
    # Input files
    # -------------------------------------------------------------------------

    fgl_path = (
        base
        / "global_precision_DWW14_vs_proposed.csv"
    )

    cpc_path = (
        base
        / "directional_Flury84_vs_proposed.csv"
    )

    loc_fgl_path = (
        base
        / "localization_DWW14_vs_proposed.csv"
    )

    psv_path = (
        psv_dir
        / "global_precision_PSV15.csv"
    )

    loc_psv_path = (
        psv_dir
        / "localization_PSV15.csv"
    )

    for path in [
        fgl_path,
        cpc_path,
        loc_fgl_path,
        psv_path,
        loc_psv_path,
    ]:
        require_file(path)

    # -------------------------------------------------------------------------
    # Read frozen results
    # -------------------------------------------------------------------------

    fgl = pd.read_csv(
        fgl_path
    )

    cpc = pd.read_csv(
        cpc_path
    )

    loc_fgl = pd.read_csv(
        loc_fgl_path
    )

    psv = pd.read_csv(
        psv_path
    )

    loc_psv = pd.read_csv(
        loc_psv_path
    )

    # Proposed rows in the FGL result file are the saved Experiment A
    # BMWG posterior results. Concatenate them with PSV15 results.
    global_all = pd.concat(
        [
            fgl,
            psv,
        ],
        ignore_index=True,
        sort=False,
    )

    # Avoid duplicated BMWG rows if future exports contain them twice.
    global_all = global_all.drop_duplicates(
        subset=[
            "family",
            "effect",
            "seed",
            "n",
            "method",
        ]
    )

    # -------------------------------------------------------------------------
    # Individual figures
    # -------------------------------------------------------------------------

    plot_q1_recovery(
        global_all,
        "sparse",
        outdir,
        args.dpi,
    )

    plot_q1_recovery(
        global_all,
        "orientation",
        outdir,
        args.dpi,
    )

    plot_delta_q(
        global_all,
        "sparse",
        outdir,
        args.dpi,
    )

    plot_delta_q(
        global_all,
        "orientation",
        outdir,
        args.dpi,
    )

    plot_orientation_axis_error(
        cpc,
        outdir,
        args.dpi,
    )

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

    # -------------------------------------------------------------------------
    # Recommended two-panel figure
    # -------------------------------------------------------------------------

    plot_orientation_global_local(
        global_all,
        cpc,
        outdir,
        args.dpi,
    )

    # -------------------------------------------------------------------------
    # Report outputs
    # -------------------------------------------------------------------------

    print(
        "\nNative-comparator figures generated successfully."
    )

    print(
        f"\nOutput directory:\n{outdir}"
    )

    print(
        "\nPDF files:"
    )

    for path in sorted(
        outdir.glob("figA_*.pdf")
    ):
        print(
            "  ",
            path.name,
        )


if __name__ == "__main__":
    main()