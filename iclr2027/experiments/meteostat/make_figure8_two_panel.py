"""
Create the final two-panel Meteostat edge-structure figure.

Panel (a)
---------
Leading-eigenvalue share for each of the 16 fixed geographic edges
under the raw, anomaly, and 12-hour innovation representations.

Panel (b)
---------
The 12 strongest sign-certain anomaly-to-innovation generalized
directional changes, with posterior 5--95% intervals.

Input files
-----------
<results-dir>/posterior_edge_variable_modes.csv
<results-dir>/directional_deformation_spectrum.csv

Default results directory
-------------------------
results/experiment_B/meteostat_context_geometry_paper

Outputs
-------
figB8_global_directional_structure.pdf
figB8_global_directional_structure.png
figB8_global_directional_structure.fig

Run from the repository root
----------------------------
python3 -u experiments/meteostat/make_figure8_two_panel.py \
    --results-dir results/experiment_B/meteostat_context_geometry_paper \
    --output-dir results/experiment_B/meteostat_context_geometry_paper/figures \
    --dpi 600
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# Publication settings
# =============================================================================

FIGSIZE = (8.4, 4.7)

BASE_FONT = 9.5
AXIS_FONT = 10.5
TICK_FONT = 8.5
EDGE_TICK_FONT = 7.3
DIRECTION_TICK_FONT = 7.4
LEGEND_FONT = 8.3
PANEL_FONT = 10.5

N_DIRECTIONAL = 12


plt.rcParams.update(
    {
        "font.size": BASE_FONT,
        "axes.labelsize": AXIS_FONT,
        "xtick.labelsize": TICK_FONT,
        "ytick.labelsize": TICK_FONT,
        "legend.fontsize": LEGEND_FONT,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


# =============================================================================
# Station names
# =============================================================================

# These reproduce the human-readable station/city names used in the
# earlier Meteostat figures.
STATION_NAME_MAP = {
    "72493": "Oakland",
    "72494": "SF",
    "72585": "Concord",
    "BFY6K": "Hayward",
    "KDVO0": "Novato",
    "KHAF0": "Half Moon Bay",
    "KPAO0": "Palo Alto",
    "KSQL0": "San Carlos",
}


def normalize_station_code(value) -> str:
    """
    Convert station identifiers read by pandas into a consistent string.

    Handles values such as 72493, "72493", or 72493.0.
    """
    if pd.isna(value):
        return ""

    text = str(value).strip()

    if text.endswith(".0"):
        candidate = text[:-2]
        if candidate.isdigit():
            text = candidate

    return text


def station_name(value) -> str:
    """
    Convert raw Meteostat station identifier to publication-facing city name.
    """
    code = normalize_station_code(value)
    return STATION_NAME_MAP.get(code, code)


def edge_label(row) -> str:
    """
    Human-readable station-pair label.
    """
    return (
        f"{station_name(row['station_i'])}"
        f"–"
        f"{station_name(row['station_j'])}"
    )


# =============================================================================
# Geometry / variable labels
# =============================================================================

def short_geometry(name: str) -> str:
    mapping = {
        "global_train_raw": "Raw",
        "global_train_anomaly": "Anomaly",
        "global_train_innovation": "Innovation",
    }

    return mapping.get(
        str(name),
        str(name).replace("_", " "),
    )


def variable_label(name: str) -> str:
    """
    Compact labels for panel (b).
    """
    text = str(name).replace("_", " ").strip().lower()

    mapping = {
        "relative humidity": "RH",
        "humidity": "RH",
        "wind speed": "wind speed",
        "temperature": "temperature",
        "pressure": "pressure",
    }

    return mapping.get(
        text,
        text,
    )


# =============================================================================
# Repository helpers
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
        "Could not locate repository root containing "
        "src/gene_module_conemala_core.py."
    )


def parse_args() -> argparse.Namespace:
    try:
        start = Path(__file__).resolve().parent
    except NameError:
        start = Path.cwd()

    repo = find_repo_root(start)

    parser = argparse.ArgumentParser(
        description=(
            "Generate the final two-panel Meteostat edge-structure figure."
        )
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=(
            repo
            / "results"
            / "experiment_B"
            / "meteostat_context_geometry_paper"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=600,
    )

    return parser.parse_args()


# =============================================================================
# Validation
# =============================================================================

def require_columns(
    df: pd.DataFrame,
    required: list[str],
    filename: str,
) -> None:

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{filename} is missing required columns:\n"
            + "\n".join(missing)
            + "\n\nAvailable columns:\n"
            + "\n".join(df.columns.astype(str))
        )


# =============================================================================
# Prepare panel (a)
# =============================================================================

def prepare_leading_share(
    modes: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:

    geometries = [
        "global_train_raw",
        "global_train_anomaly",
        "global_train_innovation",
    ]

    lead = modes.loc[
        (modes["mode_rank"] == 1)
        & modes["geometry"].isin(geometries)
    ].copy()

    if lead.empty:
        raise ValueError(
            "No mode_rank=1 rows were found for the three "
            "global Meteostat geometries."
        )

    # Establish a common edge ordering.
    edge_reference = (
        lead.sort_values("edge_index")
        .drop_duplicates("edge_index")
        .copy()
    )

    edge_indices = (
        edge_reference["edge_index"]
        .to_numpy()
    )

    labels = [
        edge_label(row)
        for _, row in edge_reference.iterrows()
    ]

    # Verify identical edge ordering for each geometry.
    for geometry in geometries:

        g = (
            lead.loc[
                lead["geometry"] == geometry
            ]
            .sort_values("edge_index")
        )

        if len(g) != len(edge_indices):
            raise ValueError(
                f"Unexpected number of edges for {geometry}: "
                f"{len(g)} instead of {len(edge_indices)}."
            )

        if not np.array_equal(
            g["edge_index"].to_numpy(),
            edge_indices,
        ):
            raise ValueError(
                f"Edge-index mismatch for geometry: {geometry}"
            )

    return lead, labels


# =============================================================================
# Prepare panel (b)
# =============================================================================

def prepare_directional(
    direction: pd.DataFrame,
) -> pd.DataFrame:

    g = direction.loc[
        (
            direction["geometry_a"]
            == "global_train_anomaly"
        )
        & (
            direction["geometry_b"]
            == "global_train_innovation"
        )
    ].copy()

    if g.empty:
        raise ValueError(
            "No anomaly-to-innovation directional rows were found."
        )

    # Posterior 5--95% interval excludes zero.
    g["sign_certain"] = (
        (g["eta_q05"] > 0.0)
        | (g["eta_q95"] < 0.0)
    )

    g["abs_eta"] = (
        g["eta_mean"].abs()
    )

    # Same rule as the previous figure generator:
    # strongest 12 sign-certain directions by |eta|.
    g = (
        g.loc[g["sign_certain"]]
        .nlargest(
            N_DIRECTIONAL,
            "abs_eta",
        )
        .copy()
    )

    # Put more negative values toward the bottom and values nearer zero upward.
    g = (
        g.sort_values("eta_mean")
        .reset_index(drop=True)
    )

    if g.empty:
        raise ValueError(
            "No sign-certain anomaly-to-innovation directions were found."
        )

    return g


def directional_labels(
    g: pd.DataFrame,
) -> list[str]:

    basic_labels = []

    for _, row in g.iterrows():

        pair = edge_label(row)

        variable = variable_label(
            row["mean_mode_dominant_variable"]
        )

        basic_labels.append(
            f"{pair} ({variable})"
        )

    # A pair may contribute more than one generalized direction.
    # If so, distinguish the duplicate entries by direction rank.
    counts = pd.Series(
        basic_labels
    ).value_counts()

    labels = []

    for text, (_, row) in zip(
        basic_labels,
        g.iterrows(),
    ):

        if counts[text] > 1:
            labels.append(
                f"{text}, dir. {int(row['mode_rank'])}"
            )
        else:
            labels.append(text)

    return labels


# =============================================================================
# Build Figure 8
# =============================================================================

def make_figure(
    modes: pd.DataFrame,
    direction: pd.DataFrame,
) -> plt.Figure:

    lead, edge_labels = (
        prepare_leading_share(modes)
    )

    directional = (
        prepare_directional(direction)
    )

    # Panel (b) gets more width because its y-axis labels are longer.
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=FIGSIZE,
        gridspec_kw={
            "width_ratios": [1.0, 1.20],
        },
    )

    # =========================================================================
    # Panel (a): leading eigenvalue share
    # =========================================================================

    geometries = [
        "global_train_raw",
        "global_train_anomaly",
        "global_train_innovation",
    ]

    x = np.arange(
        len(edge_labels)
    )

    for geometry in geometries:

        g = (
            lead.loc[
                lead["geometry"] == geometry
            ]
            .sort_values("edge_index")
        )

        ax1.plot(
            x,
            g[
                "eigenvalue_share_mean"
            ].to_numpy(dtype=float),
            marker="o",
            markersize=3.3,
            linewidth=1.25,
            label=short_geometry(geometry),
        )

    ax1.set_ylabel(
        "Leading eigenvalue share",
        fontsize=AXIS_FONT,
    )

    ax1.set_xlabel(
        "Station edge",
        fontsize=AXIS_FONT,
        labelpad=3,
    )

    ax1.set_ylim(
        0.0,
        1.05,
    )

    ax1.set_xticks(x)

    ax1.set_xticklabels(
        edge_labels,
        rotation=58,
        ha="right",
        rotation_mode="anchor",
        fontsize=EDGE_TICK_FONT,
    )

    ax1.tick_params(
        axis="y",
        labelsize=TICK_FONT,
    )

    ax1.legend(
        frameon=False,
        fontsize=LEGEND_FONT,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        columnspacing=0.7,
        handlelength=1.4,
    )

    ax1.grid(
        axis="y",
        alpha=0.20,
        linewidth=0.7,
    )

    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax1.text(
        0.01,
        0.98,
        "(a)",
        transform=ax1.transAxes,
        ha="left",
        va="top",
        fontsize=PANEL_FONT,
        fontweight="bold",
    )

    # =========================================================================
    # Panel (b): generalized directional deformation
    # =========================================================================

    labels = (
        directional_labels(
            directional
        )
    )

    y = np.arange(
        len(directional)
    )

    eta = (
        directional["eta_mean"]
        .to_numpy(dtype=float)
    )

    eta_low = (
        directional["eta_q05"]
        .to_numpy(dtype=float)
    )

    eta_high = (
        directional["eta_q95"]
        .to_numpy(dtype=float)
    )

    xerr = np.vstack(
        [
            eta - eta_low,
            eta_high - eta,
        ]
    )

    ax2.errorbar(
        eta,
        y,
        xerr=xerr,
        fmt="o",
        markersize=3.8,
        linewidth=1.0,
        capsize=2.4,
    )

    ax2.axvline(
        0.0,
        linewidth=0.9,
    )

    ax2.set_yticks(y)

    ax2.set_yticklabels(
        labels,
        fontsize=DIRECTION_TICK_FONT,
    )

    ax2.set_xlabel(
        r"Directional deformation $\eta=\log\lambda$",
        fontsize=AXIS_FONT,
        labelpad=3,
    )

    ax2.tick_params(
        axis="x",
        labelsize=TICK_FONT,
    )

    ax2.grid(
        axis="x",
        alpha=0.20,
        linewidth=0.7,
    )

    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax2.text(
        0.01,
        0.98,
        "(b)",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=PANEL_FONT,
        fontweight="bold",
    )

    # =========================================================================
    # Layout
    # =========================================================================

    # No internal plot titles. The paper caption carries the interpretation.
    #
    # The relatively large bottom margin is intentional because panel (a)
    # has 16 rotated geographic edge labels.
    #
    # wspace is deliberately generous because panel (b) has long city-pair
    # labels on its y axis.
    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=0.34,
        top=0.94,
        wspace=0.72,
    )

    return fig


# =============================================================================
# Saving
# =============================================================================

def save_figure(
    fig: plt.Figure,
    output_dir: Path,
    dpi: int,
) -> None:

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    stem = (
        output_dir
        / "figB8_global_directional_structure"
    )

    fig.savefig(
        stem.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.03,
    )

    fig.savefig(
        stem.with_suffix(".png"),
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.03,
    )

    with (
        stem.with_suffix(".fig")
    ).open("wb") as handle:
        pickle.dump(
            fig,
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    plt.close(fig)

    print(
        "\nFigure 8 generated successfully."
    )

    print(
        f"PDF : {stem.with_suffix('.pdf')}"
    )

    print(
        f"PNG : {stem.with_suffix('.png')}"
    )

    print(
        f"FIG : {stem.with_suffix('.fig')}"
    )


# =============================================================================
# Main
# =============================================================================

def main() -> None:

    args = parse_args()

    results_dir = (
        args.results_dir
        .expanduser()
        .resolve()
    )

    if args.output_dir is None:
        output_dir = (
            results_dir
            / "figures"
        )
    else:
        output_dir = (
            args.output_dir
            .expanduser()
            .resolve()
        )

    modes_path = (
        results_dir
        / "posterior_edge_variable_modes.csv"
    )

    direction_path = (
        results_dir
        / "directional_deformation_spectrum.csv"
    )

    if not modes_path.exists():
        raise FileNotFoundError(
            f"Missing input file:\n{modes_path}"
        )

    if not direction_path.exists():
        raise FileNotFoundError(
            f"Missing input file:\n{direction_path}"
        )

    modes = pd.read_csv(
        modes_path
    )

    direction = pd.read_csv(
        direction_path
    )

    require_columns(
        modes,
        [
            "geometry",
            "edge_index",
            "station_i",
            "station_j",
            "mode_rank",
            "eigenvalue_share_mean",
        ],
        modes_path.name,
    )

    require_columns(
        direction,
        [
            "geometry_a",
            "geometry_b",
            "station_i",
            "station_j",
            "mode_rank",
            "eta_mean",
            "eta_q05",
            "eta_q95",
            "mean_mode_dominant_variable",
        ],
        direction_path.name,
    )

    print(
        "Reading:",
        modes_path,
    )

    print(
        "Reading:",
        direction_path,
    )

    print(
        "\nStation-code mapping used:"
    )

    for code, name in STATION_NAME_MAP.items():
        print(
            f"  {code:>6s} -> {name}"
        )

    fig = make_figure(
        modes,
        direction,
    )

    save_figure(
        fig,
        output_dir,
        args.dpi,
    )


if __name__ == "__main__":
    main()