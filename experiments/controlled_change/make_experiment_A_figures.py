#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_experiment_A_figures.py
============================

Paper-ready plotting script for Experiment A v2.

This REPLACES the previous plotting script.

Main corrections relative to the earlier version
-------------------------------------------------
1. Sensitivity plots no longer show the horizontal R_e=0.95 line.
   That threshold belongs to the edge-level evidence statistic R_e, not to
   sensitivity.

2. Sensitivity points are annotated by the actual detection fraction
   (e.g. 4/5), making the five-independent-replicate design transparent.

3. Null contraction is computed from independent-replicate summaries and shows
   mean +/- sample SD across replicate seeds.  The n^{-1/2} curve is displayed
   only as an empirical reference, not as a fitted/theoretical rate.

4. Magnitude-recovery figures show mean +/- sample SD across independent
   replicate datasets and retain the y=x ideal-recovery reference.

5. R_e evidence plots show the mean curve plus the individual replicate values
   when edge_change_results.csv is available.  The R_e=0.95 decision threshold
   and null reference R_e=0.5 are appropriate here.

6. Directional plots are separated by perturbation family rather than placing
   sparse, orientation, and mixed results in one crowded figure.

7. All paper figures are made only from comparisons whose required posterior
   fits passed the diagnostic gate when that flag is available.

Run from the repository root
----------------------------

Pilot:
    python3 -u experiments/controlled_change/make_experiment_A_figures.py \
        --profile pilot

Paper:
    python3 -u experiments/controlled_change/make_experiment_A_figures.py \
        --profile paper

Optional explicit results directory:
    python3 -u experiments/controlled_change/make_experiment_A_figures.py \
        --results-dir /absolute/path/to/results

Outputs
-------
<results_dir>/figures/

    figA1_detection_sparse.pdf
    figA2_detection_orientation.pdf
    figA3_null_contraction.pdf
    figA4_magnitude_sparse.pdf
    figA5_magnitude_orientation.pdf
    figA6_separation_sparse.pdf
    figA7_separation_orientation.pdf
    figA8_mixed_detection.pdf
    figA9_direction_alignment_sparse.pdf
    figA10_direction_alignment_orientation.pdf
    figA11_sign_recovery_sparse.pdf
    figA12_sign_recovery_orientation.pdf

PNG copies at 300 dpi are also written for quick inspection.

Suggested main-paper figures
----------------------------
Main text:
    A1, A2, A3
or
    A2, A3, plus either A1 or A7 depending on space.

Supplement:
    A4-A12.

The code deliberately does NOT combine panels; compose panels in LaTeX so the
same single-panel PDFs can be reused in the main paper and supplement.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[2]


# =============================================================================
# General helpers
# =============================================================================

def require_columns(
    df: pd.DataFrame,
    columns: Iterable[str],
    filename: str,
) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"{filename} is missing required columns: {missing}\n"
            f"Available columns:\n{list(df.columns)}"
        )


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    text = series.astype(str).str.strip().str.lower()
    return text.isin({"true", "1", "yes", "y"})


def diagnostic_filter(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    flag = "required_condition_diagnostics_pass"
    if flag in out.columns:
        out = out.loc[_as_bool(out[flag])].copy()
    return out


def save_figure(fig: plt.Figure, pdf_path: Path) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(pdf_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def sample_sd(x: pd.Series) -> float:
    x = pd.to_numeric(x, errors="coerce").dropna()
    if len(x) <= 1:
        return 0.0
    return float(x.std(ddof=1))


def add_fraction_labels(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    numer: np.ndarray,
    denom: np.ndarray,
) -> None:
    """
    Add k/J labels above sensitivity markers.
    """
    for xi, yi, a, b in zip(x, y, numer, denom):
        if not np.isfinite(yi) or b <= 0:
            continue
        offset = 7 if yi < 0.92 else -17
        va = "bottom" if yi < 0.92 else "top"
        ax.annotate(
            f"{int(a)}/{int(b)}",
            (xi, yi),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=8,
        )


# =============================================================================
# Figure A1/A2: detection boundary
# =============================================================================

def plot_detection(
    det: pd.DataFrame,
    family: str,
    out: Path,
) -> None:
    sub = det.loc[det["family"] == family].copy()
    if sub.empty:
        print(f"[skip] no detection rows for family={family}")
        return

    require_columns(
        sub,
        [
            "n_obs",
            "target_effect",
            "sensitivity",
            "TP",
            "FN",
        ],
        "detection_boundary_summary.csv",
    )

    fig, ax = plt.subplots(figsize=(6.25, 4.6))

    for n in sorted(sub["n_obs"].unique()):
        g = (
            sub.loc[sub["n_obs"] == n]
            .sort_values("target_effect")
            .copy()
        )
        x = g["target_effect"].to_numpy(float)
        y = g["sensitivity"].to_numpy(float)

        line, = ax.plot(
            x,
            y,
            marker="o",
            linewidth=2,
            label=f"n={int(n)}",
        )

        numer = g["TP"].to_numpy(float)
        denom = (g["TP"] + g["FN"]).to_numpy(float)
        add_fraction_labels(ax, x, y, numer, denom)

    ax.set_ylim(-0.04, 1.06)
    ax.set_xlabel(r"Planted AIRM deformation $D^\star$")
    ax.set_ylabel("Sensitivity")
    ax.set_title(f"{family.capitalize()} change detection")
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)

    # IMPORTANT: no R_e=0.95 horizontal line here.  That threshold applies to
    # the evidence statistic, not to sensitivity.
    save_figure(fig, out)


# =============================================================================
# Figure A3: finite-sample null contraction
# =============================================================================

def build_seed_level_null(null_results: pd.DataFrame) -> pd.DataFrame:
    """
    First average the six null edges within each independent dataset/seed,
    then use the seed as the independent replicate for uncertainty bars.
    """
    g = diagnostic_filter(null_results)

    require_columns(
        g,
        [
            "dataset_seed",
            "n_obs",
            "null_D_mean",
            "null_D_quantile",
        ],
        "null_distance_results.csv",
    )

    seed_level = (
        g.groupby(["dataset_seed", "n_obs"], as_index=False)
        .agg(
            null_mean=("null_D_mean", "mean"),
            null_q95=("null_D_quantile", "mean"),
        )
    )
    return seed_level


def plot_null_contraction(
    null_results: pd.DataFrame,
    null_summary: pd.DataFrame,
    out: Path,
) -> None:
    """
    Prefer raw null_distance_results.csv for seed-level uncertainty bars.
    Fall back to null_distance_summary.csv if raw results are unavailable.
    """
    if null_results is not None and len(null_results):
        seed_level = build_seed_level_null(null_results)
        agg = (
            seed_level.groupby("n_obs", as_index=False)
            .agg(
                null_mean=("null_mean", "mean"),
                null_mean_sd=("null_mean", sample_sd),
                null_q95=("null_q95", "mean"),
                null_q95_sd=("null_q95", sample_sd),
                n_replicates=("dataset_seed", "nunique"),
            )
            .sort_values("n_obs")
        )
    else:
        require_columns(
            null_summary,
            [
                "n_obs",
                "null_D_mean_across_datasets",
                "null_D_q_across_datasets_mean",
            ],
            "null_distance_summary.csv",
        )
        agg = (
            null_summary.groupby("n_obs", as_index=False)
            .agg(
                null_mean=("null_D_mean_across_datasets", "mean"),
                null_q95=("null_D_q_across_datasets_mean", "mean"),
            )
            .sort_values("n_obs")
        )
        agg["null_mean_sd"] = 0.0
        agg["null_q95_sd"] = 0.0

    x = agg["n_obs"].to_numpy(float)

    fig, ax = plt.subplots(figsize=(6.25, 4.6))

    ax.errorbar(
        x,
        agg["null_mean"].to_numpy(float),
        yerr=agg["null_mean_sd"].to_numpy(float),
        marker="o",
        linewidth=2,
        capsize=3,
        label=r"Mean $D_{\rm null}$",
    )

    ax.errorbar(
        x,
        agg["null_q95"].to_numpy(float),
        yerr=agg["null_q95_sd"].to_numpy(float),
        marker="s",
        linewidth=2,
        capsize=3,
        label=r"Mean null 95th percentile",
    )

    if len(agg) >= 2:
        n0 = float(x[0])
        y0 = float(agg["null_mean"].iloc[0])
        ref = y0 * np.sqrt(n0 / x)
        ax.plot(
            x,
            ref,
            linestyle=":",
            linewidth=1.7,
            label=r"$n^{-1/2}$ empirical reference",
        )

    ax.set_xlabel("Sample size $n$")
    ax.set_ylabel("AIRM distance")
    ax.set_title("Finite-sample null-distance contraction")
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)

    save_figure(fig, out)


# =============================================================================
# Figure A4/A5: magnitude recovery
# =============================================================================

def seed_level_magnitude(
    edge: pd.DataFrame,
    family: str,
) -> pd.DataFrame:
    g = diagnostic_filter(edge)
    require_columns(
        g,
        [
            "dataset_seed",
            "n_obs",
            "family",
            "target_effect",
            "planted_changed",
            "D_post_mean",
        ],
        "edge_change_results.csv",
    )

    g = g.loc[
        (g["family"] == family)
        & _as_bool(g["planted_changed"])
    ].copy()

    # For sparse/orientation there is one planted changed edge per condition.
    # The grouping remains valid even if this is later generalized.
    return (
        g.groupby(
            ["dataset_seed", "n_obs", "family", "target_effect"],
            as_index=False,
        )
        .agg(D_post=("D_post_mean", "mean"))
    )


def plot_magnitude(
    det: pd.DataFrame,
    edge: Optional[pd.DataFrame],
    family: str,
    out: Path,
) -> None:
    sub = det.loc[det["family"] == family].copy()
    if sub.empty:
        return

    fig, ax = plt.subplots(figsize=(6.25, 4.6))

    xmin = float(sub["target_effect"].min())
    xmax = float(sub["target_effect"].max())
    ax.plot(
        [xmin, xmax],
        [xmin, xmax],
        linestyle="--",
        linewidth=1.5,
        label="Ideal recovery",
    )

    if edge is not None and len(edge):
        seed = seed_level_magnitude(edge, family)
        agg = (
            seed.groupby(["n_obs", "target_effect"], as_index=False)
            .agg(
                mean_D=("D_post", "mean"),
                sd_D=("D_post", sample_sd),
            )
        )

        for n in sorted(agg["n_obs"].unique()):
            g = agg.loc[agg["n_obs"] == n].sort_values("target_effect")
            ax.errorbar(
                g["target_effect"].to_numpy(float),
                g["mean_D"].to_numpy(float),
                yerr=g["sd_D"].to_numpy(float),
                marker="o",
                linewidth=2,
                capsize=3,
                label=f"n={int(n)}",
            )
    else:
        for n in sorted(sub["n_obs"].unique()):
            g = sub.loc[sub["n_obs"] == n].sort_values("target_effect")
            ax.plot(
                g["target_effect"],
                g["mean_D_post_changed"],
                marker="o",
                linewidth=2,
                label=f"n={int(n)}",
            )

    ax.set_xlabel(r"True deformation $D^\star$")
    ax.set_ylabel("Mean posterior AIRM distance")
    ax.set_title(f"{family.capitalize()} deformation recovery")
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)

    save_figure(fig, out)


# =============================================================================
# Figure A6/A7: continuous null-calibrated evidence
# =============================================================================

def changed_edge_evidence(
    edge: pd.DataFrame,
    family: str,
) -> pd.DataFrame:
    g = diagnostic_filter(edge)
    require_columns(
        g,
        [
            "dataset_seed",
            "n_obs",
            "family",
            "target_effect",
            "planted_changed",
            "null_calibrated_separation_score",
        ],
        "edge_change_results.csv",
    )
    return g.loc[
        (g["family"] == family)
        & _as_bool(g["planted_changed"])
    ].copy()


def plot_separation(
    det: pd.DataFrame,
    edge: Optional[pd.DataFrame],
    family: str,
    out: Path,
) -> None:
    sub = det.loc[det["family"] == family].copy()
    if sub.empty:
        return

    fig, ax = plt.subplots(figsize=(6.25, 4.6))

    # Individual replicate values first, when available.
    if edge is not None and len(edge):
        seed = changed_edge_evidence(edge, family)

        for n in sorted(seed["n_obs"].unique()):
            s = seed.loc[seed["n_obs"] == n].copy()
            # Small deterministic x-jitter only to reveal overlapping seed
            # values; it has no statistical meaning.
            unique_seeds = sorted(s["dataset_seed"].unique())
            offsets = np.linspace(-0.012, 0.012, len(unique_seeds))
            offset_map = dict(zip(unique_seeds, offsets))
            x = (
                s["target_effect"].to_numpy(float)
                + s["dataset_seed"].map(offset_map).to_numpy(float)
            )
            ax.scatter(
                x,
                s["null_calibrated_separation_score"].to_numpy(float),
                s=22,
                alpha=0.35,
            )

    for n in sorted(sub["n_obs"].unique()):
        g = sub.loc[sub["n_obs"] == n].sort_values("target_effect")
        ax.plot(
            g["target_effect"],
            g["mean_separation_score_changed"],
            marker="o",
            linewidth=2,
            label=f"Mean, n={int(n)}",
        )

    ax.axhline(
        0.95,
        linestyle="--",
        linewidth=1.5,
        label=r"Decision threshold $R_e=0.95$",
    )
    ax.axhline(
        0.50,
        linestyle=":",
        linewidth=1.5,
        label=r"Null reference $R_e=0.5$",
    )

    ax.set_ylim(0.25, 1.02)
    ax.set_xlabel(r"Planted AIRM deformation $D^\star$")
    ax.set_ylabel(
        r"$R_e=P(D_{e,c}>D_{e,\mathrm{null}})$"
    )
    ax.set_title(f"{family.capitalize()} null-calibrated evidence")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.18)

    save_figure(fig, out)


# =============================================================================
# Figure A8: mixed multi-edge detection
# =============================================================================

def plot_mixed_detection(det: pd.DataFrame, out: Path) -> None:
    sub = det.loc[det["family"] == "mixed"].copy()
    if sub.empty:
        return

    # There is normally one mixed effect size.  If more are added later,
    # plot the first one and state it explicitly in the title.
    effect = float(sorted(sub["target_effect"].unique())[0])
    sub = (
        sub.loc[np.isclose(sub["target_effect"], effect)]
        .sort_values("n_obs")
        .copy()
    )

    fig, ax = plt.subplots(figsize=(6.25, 4.6))

    ax.plot(
        sub["n_obs"],
        sub["sensitivity"],
        marker="o",
        linewidth=2,
        label="Sensitivity",
    )
    ax.plot(
        sub["n_obs"],
        sub["specificity"],
        marker="s",
        linewidth=2,
        label="Specificity",
    )

    numer = sub["TP"].to_numpy(float)
    denom = (sub["TP"] + sub["FN"]).to_numpy(float)
    add_fraction_labels(
        ax,
        sub["n_obs"].to_numpy(float),
        sub["sensitivity"].to_numpy(float),
        numer,
        denom,
    )

    ax.set_ylim(-0.04, 1.06)
    ax.set_xlabel("Sample size $n$")
    ax.set_ylabel("Rate")
    ax.set_title(
        rf"Mixed multi-edge detection at $D^\star={effect:g}$"
    )
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)

    save_figure(fig, out)


# =============================================================================
# Figure A9-A12: directional recovery, separated by family
# =============================================================================

def seed_level_directional(
    directional: pd.DataFrame,
    family: str,
    value_col: str,
    require_identifiable: bool,
) -> pd.DataFrame:
    g = diagnostic_filter(directional)

    required = [
        "dataset_seed",
        "n_obs",
        "family",
        "target_effect",
        "true_active_mode",
        value_col,
    ]
    if require_identifiable:
        required.append("true_mode_identifiable")

    require_columns(g, required, "directional_results.csv")

    g = g.loc[
        (g["family"] == family)
        & _as_bool(g["true_active_mode"])
    ].copy()

    if require_identifiable:
        g = g.loc[_as_bool(g["true_mode_identifiable"])].copy()

    g[value_col] = pd.to_numeric(g[value_col], errors="coerce")
    g = g.dropna(subset=[value_col])

    if g.empty:
        return pd.DataFrame()

    # First average over active modes/changed edges inside one independent
    # dataset, then quantify variability across independent datasets.
    return (
        g.groupby(
            ["dataset_seed", "n_obs", "target_effect"],
            as_index=False,
        )
        .agg(value=(value_col, "mean"))
    )


def plot_directional_metric(
    directional: pd.DataFrame,
    family: str,
    value_col: str,
    ylabel: str,
    title: str,
    out: Path,
    require_identifiable: bool,
) -> None:
    seed = seed_level_directional(
        directional,
        family=family,
        value_col=value_col,
        require_identifiable=require_identifiable,
    )
    if seed.empty:
        print(
            f"[skip] no directional rows for family={family}, "
            f"metric={value_col}"
        )
        return

    agg = (
        seed.groupby(["n_obs", "target_effect"], as_index=False)
        .agg(
            mean_value=("value", "mean"),
            sd_value=("value", sample_sd),
        )
    )

    fig, ax = plt.subplots(figsize=(6.25, 4.6))

    for n in sorted(agg["n_obs"].unique()):
        g = agg.loc[agg["n_obs"] == n].sort_values("target_effect")
        ax.errorbar(
            g["target_effect"].to_numpy(float),
            g["mean_value"].to_numpy(float),
            yerr=g["sd_value"].to_numpy(float),
            marker="o",
            linewidth=2,
            capsize=3,
            label=f"n={int(n)}",
        )

    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel(r"Planted AIRM deformation $D^\star$")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)

    save_figure(fig, out)


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create corrected paper-ready Experiment A figures."
    )
    parser.add_argument(
        "--profile",
        choices=["pilot", "paper"],
        default="pilot",
    )
    parser.add_argument(
        "--results-dir",
        default=None,
        help="Optional explicit Experiment A v2 results directory.",
    )
    args = parser.parse_args()

    if args.results_dir is None:
        results_dir = (
            REPO_ROOT
            / "results"
            / "experiment_A"
            / "controlled_structural_change_v2"
            / args.profile
        )
    else:
        results_dir = Path(args.results_dir).expanduser().resolve()

    if not results_dir.exists():
        raise FileNotFoundError(
            f"Results directory not found:\n{results_dir}"
        )

    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    det_path = results_dir / "detection_boundary_summary.csv"
    null_summary_path = results_dir / "null_distance_summary.csv"
    null_results_path = results_dir / "null_distance_results.csv"
    edge_path = results_dir / "edge_change_results.csv"
    directional_path = results_dir / "directional_results.csv"

    if not det_path.exists():
        raise FileNotFoundError(f"Missing {det_path}")
    if not null_summary_path.exists():
        raise FileNotFoundError(f"Missing {null_summary_path}")

    det = pd.read_csv(det_path)
    null_summary = pd.read_csv(null_summary_path)

    edge = pd.read_csv(edge_path) if edge_path.exists() else None
    null_results = (
        pd.read_csv(null_results_path)
        if null_results_path.exists()
        else None
    )
    directional = (
        pd.read_csv(directional_path)
        if directional_path.exists()
        else None
    )

    require_columns(
        det,
        [
            "n_obs",
            "family",
            "target_effect",
            "sensitivity",
            "specificity",
            "TP",
            "FP",
            "FN",
            "TN",
            "mean_separation_score_changed",
            "mean_separation_score_unchanged",
            "mean_D_post_changed",
        ],
        "detection_boundary_summary.csv",
    )

    # Main detection figures.
    plot_detection(
        det,
        "sparse",
        fig_dir / "figA1_detection_sparse.pdf",
    )
    plot_detection(
        det,
        "orientation",
        fig_dir / "figA2_detection_orientation.pdf",
    )
    plot_null_contraction(
        null_results=null_results,
        null_summary=null_summary,
        out=fig_dir / "figA3_null_contraction.pdf",
    )

    # Magnitude recovery.
    plot_magnitude(
        det,
        edge,
        "sparse",
        fig_dir / "figA4_magnitude_sparse.pdf",
    )
    plot_magnitude(
        det,
        edge,
        "orientation",
        fig_dir / "figA5_magnitude_orientation.pdf",
    )

    # Continuous evidence.
    plot_separation(
        det,
        edge,
        "sparse",
        fig_dir / "figA6_separation_sparse.pdf",
    )
    plot_separation(
        det,
        edge,
        "orientation",
        fig_dir / "figA7_separation_orientation.pdf",
    )

    # Multi-edge robustness.
    plot_mixed_detection(
        det,
        fig_dir / "figA8_mixed_detection.pdf",
    )

    # Directional validation.
    if directional is not None and len(directional):
        plot_directional_metric(
            directional,
            family="sparse",
            value_col="direction_alignment_mean",
            ylabel="Mean matched-direction alignment",
            title="Sparse deformation-direction recovery",
            out=fig_dir / "figA9_direction_alignment_sparse.pdf",
            require_identifiable=True,
        )
        plot_directional_metric(
            directional,
            family="orientation",
            value_col="direction_alignment_mean",
            ylabel="Mean matched-direction alignment",
            title="Orientation deformation-direction recovery",
            out=fig_dir / "figA10_direction_alignment_orientation.pdf",
            require_identifiable=True,
        )
        plot_directional_metric(
            directional,
            family="sparse",
            value_col="sign_recovery_probability",
            ylabel="Mean sign-recovery probability",
            title="Sparse strengthening/weakening recovery",
            out=fig_dir / "figA11_sign_recovery_sparse.pdf",
            require_identifiable=False,
        )
        plot_directional_metric(
            directional,
            family="orientation",
            value_col="sign_recovery_probability",
            ylabel="Mean sign-recovery probability",
            title="Orientation strengthening/weakening recovery",
            out=fig_dir / "figA12_sign_recovery_orientation.pdf",
            require_identifiable=False,
        )
    else:
        print(
            "[note] directional_results.csv unavailable; "
            "directional figures A9-A12 were skipped."
        )

    print("\nCorrected Experiment A figures written to:")
    print(fig_dir)
    print("\nPDF files:")
    for path in sorted(fig_dir.glob("figA*.pdf")):
        print("  ", path.name)


if __name__ == "__main__":
    main()
