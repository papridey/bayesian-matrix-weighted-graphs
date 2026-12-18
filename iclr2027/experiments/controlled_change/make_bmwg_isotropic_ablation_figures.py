"""
Publication figures for the BMWG versus Isotropic BMWG
representation ablation.

The plotting code accepts both historical internal ``bmvg_`` column names
and newer ``bmwg_`` names. All publication-facing labels use BMWG.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# Plot defaults
# =============================================================================

BASE_FONT = 13
LABEL_FONT = 14
TICK_FONT = 12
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

def find_repo_root(start: Path) -> Path:
    start = start.resolve()

    for candidate in (start, *start.parents):
        if (
            candidate
            / "src"
            / "gene_module_conemala_core.py"
        ).exists():
            return candidate

    raise FileNotFoundError(
        "Could not find the repository root."
    )


def family_label(family: str) -> str:
    if family == "sparse":
        return "one-direction"

    if family == "orientation":
        return "orientation"

    return family.replace("_", " ")


def first_existing_column(
    df: pd.DataFrame,
    candidates: list[str],
    description: str,
) -> str:
    """
    Return the first available column among candidate historical/new names.
    """

    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        f"Could not find column for {description}.\n"
        f"Tried: {candidates}\n"
        f"Available columns:\n{list(df.columns)}"
    )


def parse_args() -> argparse.Namespace:
    try:
        start = Path(__file__).resolve().parent
    except NameError:
        start = Path.cwd()

    repo = find_repo_root(start)

    parser = argparse.ArgumentParser(
        description=(
            "Create publication figures for the "
            "BMWG versus Isotropic BMWG ablation."
        )
    )

    parser.add_argument(
        "--csv",
        type=Path,
        default=(
            repo
            / "results"
            / "experiment_A"
            / "bmwg_isotropic_ablation"
            / "paper"
            / "BMWG_isotropic_ablation.csv"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            repo
            / "results"
            / "experiment_A"
            / "bmwg_isotropic_ablation"
            / "paper"
            / "figures"
        ),
    )

    return parser.parse_args()


def save_figure(
    fig: plt.Figure,
    out: Path,
    stem: str,
) -> None:

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        out / f"{stem}.pdf",
        bbox_inches="tight",
    )

    fig.savefig(
        out / f"{stem}.png",
        dpi=600,
        bbox_inches="tight",
    )

    with (
        out / f"{stem}.fig"
    ).open("wb") as handle:
        pickle.dump(
            fig,
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    plt.close(fig)


def prepare_axis(ax: plt.Axes) -> None:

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
# Figure 1: deformation error versus sample size
# =============================================================================

def plot_deformation_error(
    df: pd.DataFrame,
    out: Path,
    bmw_delta_col: str,
) -> None:

    iso_delta_col = (
        "isotropic_changed_edge_delta_w_rel_fro"
    )

    if iso_delta_col not in df.columns:
        raise ValueError(
            f"Missing required column: {iso_delta_col}"
        )

    stats = (
        df.groupby(
            ["family", "n"],
            as_index=False,
        )
        .agg(
            bmw_mean=(
                bmw_delta_col,
                "mean",
            ),
            bmw_sd=(
                bmw_delta_col,
                "std",
            ),
            iso_mean=(
                iso_delta_col,
                "mean",
            ),
            iso_sd=(
                iso_delta_col,
                "std",
            ),
        )
    )

    fig, ax = plt.subplots(
        figsize=(6.6, 4.4)
    )

    for family in [
        "sparse",
        "orientation",
    ]:

        g = (
            stats.loc[
                stats["family"] == family
            ]
            .sort_values("n")
            .copy()
        )

        if g.empty:
            continue

        label = family_label(family)

        ax.errorbar(
            g["n"],
            g["bmw_mean"],
            yerr=g["bmw_sd"],
            marker="o",
            linewidth=2.0,
            markersize=6,
            capsize=3,
            label=f"BMWG — {label}",
        )

        ax.errorbar(
            g["n"],
            g["iso_mean"],
            yerr=g["iso_sd"],
            marker="s",
            linestyle="--",
            linewidth=2.0,
            markersize=6,
            capsize=3,
            label=f"Isotropic BMWG — {label}",
        )

    ax.set_xticks(
        [200, 500, 1000]
    )

    ax.set_xlabel(
        r"Sample size $n$"
    )

    ax.set_ylabel(
        "Relative deformation error"
    )

    ax.set_ylim(
        bottom=0.0
    )

    prepare_axis(ax)

    ax.legend(
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        fontsize=LEGEND_FONT,
        columnspacing=1.1,
        handlelength=2.2,
    )

    fig.subplots_adjust(
        left=0.14,
        right=0.98,
        bottom=0.16,
        top=0.80,
    )

    save_figure(
        fig,
        out,
        "fig_bmwg_isotropic_deformation_error",
    )


# =============================================================================
# Figure 2: AIRM recovery at n=1000
# =============================================================================

def plot_airm_recovery(
    df: pd.DataFrame,
    out: Path,
    bmw_airm_col: str,
) -> None:

    iso_airm_col = (
        "isotropic_changed_edge_airm_postmean"
    )

    if iso_airm_col not in df.columns:
        raise ValueError(
            f"Missing required column: {iso_airm_col}"
        )

    if "true_changed_edge_airm" not in df.columns:
        raise ValueError(
            "Missing required column: true_changed_edge_airm"
        )

    n1000 = (
        df.loc[
            df["n"] == 1000
        ]
        .groupby(
            ["family", "effect"],
            as_index=False,
        )
        .agg(
            true=(
                "true_changed_edge_airm",
                "mean",
            ),
            bmw=(
                bmw_airm_col,
                "mean",
            ),
            bmw_sd=(
                bmw_airm_col,
                "std",
            ),
            iso=(
                iso_airm_col,
                "mean",
            ),
            iso_sd=(
                iso_airm_col,
                "std",
            ),
        )
    )

    if n1000.empty:
        raise ValueError(
            "No n=1000 rows were found in the isotropic-ablation CSV."
        )

    fig, ax = plt.subplots(
        figsize=(6.6, 4.4)
    )

    effects = np.array(
        sorted(
            n1000["effect"].unique()
        ),
        dtype=float,
    )

    # Ideal target line.
    ax.plot(
        effects,
        effects,
        linestyle=":",
        linewidth=1.8,
        label="Ideal recovery",
    )

    for family in [
        "sparse",
        "orientation",
    ]:

        g = (
            n1000.loc[
                n1000["family"] == family
            ]
            .sort_values("effect")
            .copy()
        )

        if g.empty:
            continue

        label = family_label(family)

        ax.errorbar(
            g["effect"],
            g["bmw"],
            yerr=g["bmw_sd"],
            marker="o",
            linewidth=2.0,
            markersize=6,
            capsize=3,
            label=f"BMWG — {label}",
        )

        ax.errorbar(
            g["effect"],
            g["iso"],
            yerr=g["iso_sd"],
            marker="s",
            linestyle="--",
            linewidth=2.0,
            markersize=6,
            capsize=3,
            label=f"Isotropic BMWG — {label}",
        )

    ax.set_xticks(
        effects
    )

    ax.set_xlim(
        effects.min() - 0.05,
        effects.max() + 0.05,
    )

    ax.set_xlabel(
        r"Target AIRM deformation $D^\star$"
    )

    ax.set_ylabel(
        "Recovered AIRM magnitude"
    )

    ax.set_ylim(
        bottom=0.0
    )

    prepare_axis(ax)

    ax.legend(
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        fontsize=9.5,
        columnspacing=1.0,
        handlelength=2.2,
    )

    fig.subplots_adjust(
        left=0.14,
        right=0.98,
        bottom=0.16,
        top=0.76,
    )

    save_figure(
        fig,
        out,
        "fig_bmwg_isotropic_airm_recovery",
    )


# =============================================================================
# Main
# =============================================================================

def main() -> None:

    args = parse_args()

    csv_path = args.csv.resolve()
    out = args.output_dir.resolve()

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Input CSV not found:\n{csv_path}"
        )

    df = pd.read_csv(
        csv_path
    )

    # Required common columns.
    common_required = [
        "family",
        "n",
        "effect",
        "true_changed_edge_airm",
        "isotropic_changed_edge_airm_postmean",
        "isotropic_changed_edge_delta_w_rel_fro",
    ]

    missing_common = [
        column
        for column in common_required
        if column not in df.columns
    ]

    if missing_common:
        raise ValueError(
            "Missing required common columns:\n"
            + "\n".join(missing_common)
            + "\n\nAvailable columns:\n"
            + "\n".join(df.columns.astype(str))
        )

    # Accept either newer BMWG or historical BMVG internal prefixes.
    bmw_airm_col = first_existing_column(
        df,
        [
            "bmwg_changed_edge_airm_postmean",
            "bmvg_changed_edge_airm_postmean",
        ],
        "BMWG changed-edge AIRM posterior mean",
    )

    bmw_delta_col = first_existing_column(
        df,
        [
            "bmwg_changed_edge_delta_w_rel_fro",
            "bmvg_changed_edge_delta_w_rel_fro",
        ],
        "BMWG changed-edge deformation error",
    )

    print(
        "Using BMWG AIRM column:",
        bmw_airm_col,
    )

    print(
        "Using BMWG deformation-error column:",
        bmw_delta_col,
    )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    plot_deformation_error(
        df,
        out,
        bmw_delta_col,
    )

    plot_airm_recovery(
        df,
        out,
        bmw_airm_col,
    )

    print(
        "\nBMWG isotropic-ablation figures generated successfully."
    )

    print(
        "  fig_bmwg_isotropic_deformation_error.pdf"
    )

    print(
        "  fig_bmwg_isotropic_airm_recovery.pdf"
    )


if __name__ == "__main__":
    main()