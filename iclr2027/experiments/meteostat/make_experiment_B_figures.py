"""
make_experiment_B_figures.py
============================

Create paper-quality figures for Experiment B (Meteostat posterior context
geometry) from the CSV files written by
run_experiment_B_meteostat_context_geometry.py.

No MCMC is rerun.

Typical usage
-------------
python3 -u experiments/meteostat/make_experiment_B_figures.py \
    --results-dir results/experiment_B/meteostat_context_geometry_paper

Outputs are written to
    <results-dir>/figures/

Each figure is saved as:
    PDF
    PNG at 600 dpi
    .fig  (pickled Matplotlib Figure object; editable later in Python)

Figures
-------
B1  Global/context AIRM summary
B2  Edgewise global-view reconfiguration
B3  Regime-anomaly pairwise AIRM heatmap
B4  Season-anomaly pairwise AIRM heatmap
B5  Leading eigenvalue share across global geometries
B6  Strongest anomaly -> innovation directional deformations
B7  Strongest global partial correlations
B8  Conditional uncertainty by variable and geometry
B9  Variable-specific effective resistance
B10 Strongest seasonal directional deformations

The fixed P(D > delta) columns are deliberately not plotted as calibrated
discovery probabilities; Experiment A showed a positive finite-sample
posterior separation floor for independent continuous posteriors.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# Publication-quality plotting defaults
# ---------------------------------------------------------------------

# These settings are deliberately larger than Matplotlib defaults because
# several figures are reduced substantially when inserted into the ICLR paper.
BASE_FONT = 20
TITLE_FONT = 22
LABEL_FONT = 20
TICK_FONT = 20
LEGEND_FONT = 16
ANNOTATION_FONT = 15

plt.rcParams.update(
    {
        "font.size": BASE_FONT,
        "axes.titlesize": TITLE_FONT,
        "axes.labelsize": LABEL_FONT,
        "xtick.labelsize": TICK_FONT,
        "ytick.labelsize": TICK_FONT,
        "legend.fontsize": LEGEND_FONT,
        "figure.titlesize": TITLE_FONT,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def short_geometry(x: str) -> str:
    mapping = {
        "global_train_raw": "Raw",
        "global_train_anomaly": "Anomaly",
        "global_train_innovation": "Innovation",
        "train_weather_regime_0_anomaly": "Regime 0",
        "train_weather_regime_1_anomaly": "Regime 1",
        "train_weather_regime_2_anomaly": "Regime 2",
        "train_weather_regime_3_anomaly": "Regime 3",
        "descriptive_winter_anomaly": "Winter",
        "descriptive_spring_anomaly": "Spring",
        "descriptive_summer_anomaly": "Summer",
        "descriptive_autumn_anomaly": "Autumn",
    }
    return mapping.get(x, x.replace("_", " "))


STATION_SHORT_NAMES = {
    "72493": "Oakland",
    "72494": "SF",
    "72585": "Hayward",
    "BFY6K": "Concord",
    "KDVO0": "Novato",
    "KHAF0": "Half Moon Bay",
    "KPAO0": "Palo Alto",
    "KSQL0": "San Carlos",
}


def short_station(x) -> str:
    """Return the compact city label used in paper figures."""
    key = str(x)
    return STATION_SHORT_NAMES.get(key, key)


def edge_label(row) -> str:
    return (
        f"{short_station(row['station_i'])}–"
        f"{short_station(row['station_j'])}"
    )


def save_figure(fig, outdir: Path, stem: str) -> None:
    """
    Save one figure in three formats.

    PDF:
        Vector output for LaTeX/main paper.

    PNG:
        High-resolution raster output at 600 dpi.

    .fig:
        Pickled Matplotlib Figure object. This can later be reopened in
        Python and labels, limits, title, fonts, etc. can be modified
        without regenerating the underlying numerical analysis.

        NOTE: this is a Python/Matplotlib figure object, not a MATLAB .fig.
        Pickled figures are most reliable when reopened with a compatible
        Matplotlib version.
    """
    outdir.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        outdir / f"{stem}.pdf",
        bbox_inches="tight",
    )

    fig.savefig(
        outdir / f"{stem}.png",
        dpi=600,
        bbox_inches="tight",
    )

    with open(outdir / f"{stem}.fig", "wb") as f:
        pickle.dump(fig, f, protocol=pickle.HIGHEST_PROTOCOL)

    plt.close(fig)


def pairwise_summary(reconfig: pd.DataFrame) -> pd.DataFrame:
    return (
        reconfig
        .groupby(
            ["comparison_family", "geometry_a", "geometry_b"],
            as_index=False,
        )
        .agg(
            mean_edge_airm=(
                "distance_between_posterior_mean_blocks", "mean"
            ),
            median_edge_airm=(
                "distance_between_posterior_mean_blocks", "median"
            ),
            max_edge_airm=(
                "distance_between_posterior_mean_blocks", "max"
            ),
            mean_posterior_draw_distance=("distance_mean", "mean"),
        )
    )


def make_symmetric_matrix(summary, family, labels, geometry_names):
    mat = np.zeros((len(labels), len(labels)), dtype=float)
    mat[:] = np.nan
    np.fill_diagonal(mat, 0.0)

    lookup = {}
    fam = summary.loc[summary["comparison_family"] == family]

    for _, row in fam.iterrows():
        key = frozenset((row["geometry_a"], row["geometry_b"]))
        lookup[key] = float(row["mean_edge_airm"])

    for i in range(len(geometry_names)):
        for j in range(i + 1, len(geometry_names)):
            key = frozenset((geometry_names[i], geometry_names[j]))
            if key in lookup:
                mat[i, j] = lookup[key]
                mat[j, i] = lookup[key]

    return mat


def annotate_heatmap(ax, mat):
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                ax.text(
                    j,
                    i,
                    f"{mat[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=ANNOTATION_FONT,
                )


# ---------------------------------------------------------------------
# Figure construction
# ---------------------------------------------------------------------

def figure_B1(reconfig, outdir):
    summary = pairwise_summary(reconfig)

    rows = []

    requested = [
        (
            "Raw vs anomaly",
            "view",
            "global_train_raw",
            "global_train_anomaly",
        ),
        (
            "Raw vs innovation",
            "view",
            "global_train_raw",
            "global_train_innovation",
        ),
        (
            "Anomaly vs innovation",
            "view",
            "global_train_anomaly",
            "global_train_innovation",
        ),
    ]

    for label, family, a, b in requested:
        hit = summary[
            (summary["comparison_family"] == family)
            & (summary["geometry_a"] == a)
            & (summary["geometry_b"] == b)
        ]

        if len(hit):
            rows.append(
                (
                    label,
                    float(hit.iloc[0]["mean_edge_airm"]),
                )
            )

    regime_mean = summary.loc[
        summary["comparison_family"] == "regime",
        "mean_edge_airm",
    ].mean()

    season_mean = summary.loc[
        summary["comparison_family"] == "season",
        "mean_edge_airm",
    ].mean()

    rows += [
        ("Between-regime\nanomaly", float(regime_mean)),
        ("Between-season\nanomaly", float(season_mean)),
    ]

    labels = [x[0] for x in rows]
    vals = [x[1] for x in rows]

    fig, ax = plt.subplots(figsize=(11.8, 6.2))

    bars = ax.bar(np.arange(len(vals)), vals)
    ax.set_ylim(0, max(vals) * 1.12)

    ax.set_ylabel(
        "Mean edgewise AIRM distance",
        fontsize=LABEL_FONT,
    )

    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(
        labels,
        rotation=18,
        ha="right",
        fontsize=TICK_FONT,
    )

    ax.tick_params(
        axis="y",
        labelsize=TICK_FONT,
    )

    ax.set_title(
        "Context-dependent spatial graph geometry",
        fontsize=TITLE_FONT,
        pad=14,
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.06,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=ANNOTATION_FONT,
        )

    fig.tight_layout()

    save_figure(
        fig,
        outdir,
        "figB1_context_airm_summary",
    )


def figure_B2(reconfig, outdir):
    view = reconfig.loc[
        reconfig["comparison_family"] == "view"
    ].copy()

    comparisons = [
        (
            "global_train_raw",
            "global_train_anomaly",
            "Raw → anomaly",
        ),
        (
            "global_train_raw",
            "global_train_innovation",
            "Raw → innovation",
        ),
        (
            "global_train_anomaly",
            "global_train_innovation",
            "Anomaly → innovation",
        ),
    ]

    first = (
        view
        .sort_values("edge_index")
        .drop_duplicates("edge_index")
    )

    labels = [
        edge_label(r)
        for _, r in first.iterrows()
    ]

    x = np.arange(len(labels))

    fig, ax = plt.subplots(
        figsize=(13.5, 6.0)
    )

    for a, b, label in comparisons:
        g = (
            view[
                (view["geometry_a"] == a)
                & (view["geometry_b"] == b)
            ]
            .sort_values("edge_index")
        )

        if len(g):
            ax.plot(
                x,
                g[
                    "distance_between_posterior_mean_blocks"
                ].to_numpy(),
                marker="o",
                markersize=5.5,
                linewidth=2.0,
                label=label,
            )

    ax.set_ylabel(
        "AIRM between posterior-mean edge blocks",
        fontsize=LABEL_FONT,
    )

    ax.set_xlabel(
        "Station edge",
        fontsize=LABEL_FONT,
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        labels,
        rotation=58,
        ha="right",
        fontsize=12,
    )

    ax.tick_params(
        axis="y",
        labelsize=TICK_FONT,
    )

    ax.set_title(
        "Edgewise reconfiguration across global weather views",
        fontsize=TITLE_FONT,
        pad=12,
    )

    ax.legend(
        frameon=False,
        fontsize=LEGEND_FONT,
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.subplots_adjust(
        bottom=0.30
    )

    save_figure(
        fig,
        outdir,
        "figB2_global_edge_reconfiguration",
    )


def figure_B3(reconfig, outdir):
    summary = pairwise_summary(reconfig)

    names = [
        "train_weather_regime_0_anomaly",
        "train_weather_regime_1_anomaly",
        "train_weather_regime_2_anomaly",
        "train_weather_regime_3_anomaly",
    ]

    labels = [
        short_geometry(x)
        for x in names
    ]

    mat = make_symmetric_matrix(
        summary,
        "regime",
        labels,
        names,
    )

    fig, ax = plt.subplots(
        figsize=(6.6, 5.8)
    )

    im = ax.imshow(mat)

    ax.set_xticks(range(4))
    ax.set_yticks(range(4))

    ax.set_xticklabels(
        labels,
        rotation=28,
        ha="right",
        fontsize=TICK_FONT,
    )

    ax.set_yticklabels(
        labels,
        fontsize=TICK_FONT,
    )

    ax.set_title(
        "Between-regime anomaly geometry",
        fontsize=TITLE_FONT,
        pad=12,
    )

    annotate_heatmap(
        ax,
        mat,
    )

    cbar = fig.colorbar(
        im,
        ax=ax,
    )

    cbar.set_label(
        "Mean edge AIRM",
        fontsize=LABEL_FONT,
    )

    cbar.ax.tick_params(
        labelsize=TICK_FONT,
    )

    fig.tight_layout()

    save_figure(
        fig,
        outdir,
        "figB3_regime_anomaly_heatmap",
    )


def figure_B4(reconfig, outdir):
    summary = pairwise_summary(reconfig)

    names = [
        "descriptive_winter_anomaly",
        "descriptive_spring_anomaly",
        "descriptive_summer_anomaly",
        "descriptive_autumn_anomaly",
    ]

    labels = [
        short_geometry(x)
        for x in names
    ]

    mat = make_symmetric_matrix(
        summary,
        "season",
        labels,
        names,
    )

    fig, ax = plt.subplots(
        figsize=(6.6, 5.8)
    )

    im = ax.imshow(mat)

    ax.set_xticks(range(4))
    ax.set_yticks(range(4))

    ax.set_xticklabels(
        labels,
        rotation=28,
        ha="right",
        fontsize=TICK_FONT,
    )

    ax.set_yticklabels(
        labels,
        fontsize=TICK_FONT,
    )

    ax.set_title(
        "Between-season anomaly geometry",
        fontsize=TITLE_FONT,
        pad=12,
    )

    annotate_heatmap(
        ax,
        mat,
    )

    cbar = fig.colorbar(
        im,
        ax=ax,
    )

    cbar.set_label(
        "Mean edge AIRM",
        fontsize=LABEL_FONT,
    )

    cbar.ax.tick_params(
        labelsize=TICK_FONT,
    )

    fig.tight_layout()

    save_figure(
        fig,
        outdir,
        "figB4_season_anomaly_heatmap",
    )


def figure_B5(modes, outdir):
    """
    MAIN-PAPER FIGURE:
    Larger figure and substantially larger edge labels than the old version.
    """

    lead = modes.loc[
        (modes["mode_rank"] == 1)
        & modes["geometry"].isin(
            [
                "global_train_raw",
                "global_train_anomaly",
                "global_train_innovation",
            ]
        )
    ].copy()

    first = (
        lead
        .sort_values("edge_index")
        .drop_duplicates("edge_index")
    )

    labels = [
        edge_label(r)
        for _, r in first.iterrows()
    ]

    x = np.arange(len(labels))

    # Larger canvas than the previous 12 x 5.
    fig, ax = plt.subplots(
        figsize=(14.0, 6.5)
    )

    for geometry in [
        "global_train_raw",
        "global_train_anomaly",
        "global_train_innovation",
    ]:

        g = (
            lead.loc[
                lead["geometry"] == geometry
            ]
            .sort_values("edge_index")
        )

        ax.plot(
            x,
            g["eigenvalue_share_mean"].to_numpy(),
            marker="o",
            markersize=6.0,
            linewidth=2.2,
            label=short_geometry(geometry),
        )

    ax.set_ylabel(
        "Leading eigenvalue share",
        fontsize=LABEL_FONT,
    )

    ax.set_xlabel(
        "Station edge",
        fontsize=LABEL_FONT,
        labelpad=10,
    )

    ax.set_ylim(
        0.0,
        1.05,
    )

    ax.set_xticks(x)

    # Previously fontsize=8. This is the main legibility fix.
    ax.set_xticklabels(
        labels,
        rotation=55,
        ha="right",
        fontsize=12.5,
    )

    ax.tick_params(
        axis="y",
        labelsize=13,
    )

    ax.set_title(
        "Leading ordinary eigenvector remains pressure-dominated across global views",
        fontsize=TITLE_FONT,
        pad=14,
    )

    ax.legend(
        frameon=False,
        fontsize=13,
        ncol=3,
        loc="lower left",
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    # Reserve enough space for long station-edge names.
    fig.subplots_adjust(
        left=0.10,
        right=0.98,
        top=0.88,
        bottom=0.31,
    )

    save_figure(
        fig,
        outdir,
        "figB5_leading_mode_share",
    )


def figure_B6(direction, outdir):
    """
    MAIN-PAPER FIGURE:
    Increased width, height, left margin, tick fonts, and axis/title fonts.
    """

    g = direction[
        (
            direction["geometry_a"]
            == "global_train_anomaly"
        )
        & (
            direction["geometry_b"]
            == "global_train_innovation"
        )
    ].copy()

    g["sign_certain"] = (
        (g["eta_q05"] > 0.0)
        | (g["eta_q95"] < 0.0)
    )

    g["abs_eta"] = (
        g["eta_mean"].abs()
    )

    g = (
        g.loc[g["sign_certain"]]
        .nlargest(12, "abs_eta")
        .copy()
    )

    g = g.sort_values(
        "eta_mean"
    )

    labels = [
        (
            f"{short_station(r.station_i)}–{short_station(r.station_j)} "
            f"({r.mean_mode_dominant_variable.replace('_', ' ')})"
        )
        for _, r in g.iterrows()
    ]

    y = np.arange(len(g))

    x = g[
        "eta_mean"
    ].to_numpy()

    xerr = np.vstack(
        [
            x - g["eta_q05"].to_numpy(),
            g["eta_q95"].to_numpy() - x,
        ]
    )

    # Larger than previous 8.5 x 6.5.
    fig, ax = plt.subplots(
        figsize=(11.0, 8.0)
    )

    ax.errorbar(
        x,
        y,
        xerr=xerr,
        fmt="o",
        markersize=6,
        capsize=4,
        elinewidth=1.8,
        capthick=1.5,
    )

    ax.axvline(
        0.0,
        linewidth=1.2,
    )

    ax.set_yticks(y)

    # Previously fontsize=8.
    ax.set_yticklabels(
        labels,
        fontsize=12.5,
    )

    ax.tick_params(
        axis="x",
        labelsize=13,
    )

    ax.set_xlabel(
        r"Directional deformation $\eta=\log\lambda$",
        fontsize=LABEL_FONT,
        labelpad=8,
    )

    ax.set_title(
        "Strongest sign-certain anomaly → innovation deformations",
        fontsize=TITLE_FONT,
        pad=14,
    )

    ax.grid(
        axis="x",
        alpha=0.25,
    )

    # Critical for the long station/variable labels.
    fig.subplots_adjust(
        left=0.40,
        right=0.97,
        top=0.90,
        bottom=0.12,
    )

    save_figure(
        fig,
        outdir,
        "figB6_anomaly_innovation_directional_eta",
    )


def figure_B7(pcorr, outdir):
    geoms = [
        "global_train_raw",
        "global_train_anomaly",
        "global_train_innovation",
    ]

    rows = []

    for geom in geoms:
        g = (
            pcorr.loc[
                pcorr["geometry"] == geom
            ]
            .nlargest(
                6,
                "absolute_posterior_mean",
            )
            .copy()
        )

        for _, r in g.iterrows():

            label = (
                f"{short_geometry(geom)}: "
                f"{short_station(r.station_a)}/"
                f"{r.variable_a.replace('_', ' ')} – "
                f"{short_station(r.station_b)}/"
                f"{r.variable_b.replace('_', ' ')}"
            )

            rows.append(
                (
                    label,
                    float(r.posterior_mean),
                    float(r.posterior_q05),
                    float(r.posterior_q95),
                )
            )

    rows = sorted(
        rows,
        key=lambda z: abs(z[1]),
        reverse=True,
    )[:12]

    rows = sorted(
        rows,
        key=lambda z: z[1],
    )

    labels = [
        r[0]
        for r in rows
    ]

    mean = np.array(
        [r[1] for r in rows]
    )

    q05 = np.array(
        [r[2] for r in rows]
    )

    q95 = np.array(
        [r[3] for r in rows]
    )

    y = np.arange(
        len(rows)
    )

    fig, ax = plt.subplots(
        figsize=(11.0, 8.0)
    )

    ax.errorbar(
        mean,
        y,
        xerr=np.vstack(
            [
                mean - q05,
                q95 - mean,
            ]
        ),
        fmt="o",
        markersize=5.5,
        capsize=4,
    )

    ax.axvline(
        0.0,
        linewidth=1.2,
    )

    ax.set_yticks(y)

    ax.set_yticklabels(
        labels,
        fontsize=13,
    )

    ax.set_xlabel(
        "Posterior partial correlation",
        fontsize=LABEL_FONT,
    )

    ax.set_title(
        "Strongest posterior partial correlations",
        fontsize=TITLE_FONT,
        pad=12,
    )

    ax.grid(
        axis="x",
        alpha=0.25,
    )

    fig.subplots_adjust(
        left=0.43,
        right=0.97,
        top=0.90,
        bottom=0.11,
    )

    save_figure(
        fig,
        outdir,
        "figB7_partial_correlations",
    )


def figure_B8(uncertainty, outdir):
    cols = [
        (
            "temperature_conditional_variance_mean",
            "Temperature",
        ),
        (
            "relative_humidity_conditional_variance_mean",
            "Relative humidity",
        ),
        (
            "wind_speed_conditional_variance_mean",
            "Wind speed",
        ),
        (
            "pressure_conditional_variance_mean",
            "Pressure",
        ),
    ]

    geoms = [
        "global_train_raw",
        "global_train_anomaly",
        "global_train_innovation",
    ]

    agg = uncertainty.groupby(
        "geometry"
    )[
        [c for c, _ in cols]
    ].mean()

    x = np.arange(
        len(cols)
    )

    width = 0.24

    fig, ax = plt.subplots(
        figsize=(9.2, 5.8)
    )

    for i, geom in enumerate(geoms):

        vals = [
            float(agg.loc[geom, c])
            for c, _ in cols
        ]

        ax.bar(
            x + (i - 1) * width,
            vals,
            width=width,
            label=short_geometry(geom),
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        [lab for _, lab in cols],
        fontsize=TICK_FONT,
    )

    ax.tick_params(
        axis="y",
        labelsize=TICK_FONT,
    )

    ax.set_ylabel(
        "Mean conditional variance",
        fontsize=LABEL_FONT,
    )

    ax.set_title(
        "Station conditional uncertainty by weather variable",
        fontsize=TITLE_FONT,
        pad=12,
    )

    ax.legend(
        frameon=False,
        fontsize=LEGEND_FONT,
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.tight_layout()

    save_figure(
        fig,
        outdir,
        "figB8_conditional_uncertainty",
    )


def figure_B9(resistance, outdir):
    agg = (
        resistance
        .groupby(
            ["geometry", "variable"],
            as_index=False,
        )
        .agg(
            mean_resistance=(
                "effective_resistance_mean",
                "mean",
            )
        )
    )

    variables = [
        "pressure",
        "temperature",
        "relative_humidity",
        "wind_speed",
    ]

    labels = [
        "Pressure",
        "Temperature",
        "Relative humidity",
        "Wind speed",
    ]

    geoms = [
        "global_train_anomaly",
        "global_train_innovation",
    ]

    x = np.arange(
        len(variables)
    )

    width = 0.34

    fig, ax = plt.subplots(
        figsize=(9.2, 5.8)
    )

    for i, geom in enumerate(geoms):

        vals = []

        for v in variables:

            hit = agg[
                (agg["geometry"] == geom)
                & (agg["variable"] == v)
            ]

            vals.append(
                float(
                    hit.iloc[0][
                        "mean_resistance"
                    ]
                )
            )

        ax.bar(
            x + (i - 0.5) * width,
            vals,
            width=width,
            label=short_geometry(geom),
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        labels,
        fontsize=TICK_FONT,
    )

    ax.tick_params(
        axis="y",
        labelsize=TICK_FONT,
    )

    ax.set_ylabel(
        "Mean variable-specific effective resistance",
        fontsize=LABEL_FONT,
    )

    ax.set_title(
        "Variable-specific spatial resistance",
        fontsize=TITLE_FONT,
        pad=12,
    )

    ax.legend(
        frameon=False,
        fontsize=LEGEND_FONT,
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.tight_layout()

    save_figure(
        fig,
        outdir,
        "figB9_effective_resistance",
    )


def figure_B10(direction, outdir):
    g = direction.loc[
        direction["comparison_family"] == "season"
    ].copy()

    g["sign_certain"] = (
        (g["eta_q05"] > 0.0)
        | (g["eta_q95"] < 0.0)
    )

    g["abs_eta"] = (
        g["eta_mean"].abs()
    )

    g = (
        g.loc[g["sign_certain"]]
        .nlargest(12, "abs_eta")
        .copy()
    )

    g = g.sort_values(
        "eta_mean"
    )

    labels = [
        (
            f"{short_geometry(r.geometry_a)}→"
            f"{short_geometry(r.geometry_b)}: "
            f"{short_station(r.station_i)}–{short_station(r.station_j)} "
            f"({r.mean_mode_dominant_variable.replace('_', ' ')})"
        )
        for _, r in g.iterrows()
    ]

    y = np.arange(
        len(g)
    )

    x = g[
        "eta_mean"
    ].to_numpy()

    xerr = np.vstack(
        [
            x - g["eta_q05"].to_numpy(),
            g["eta_q95"].to_numpy() - x,
        ]
    )

    fig, ax = plt.subplots(
        figsize=(11.5, 8.0)
    )

    ax.errorbar(
        x,
        y,
        xerr=xerr,
        fmt="o",
        markersize=5.5,
        capsize=4,
    )

    ax.axvline(
        0.0,
        linewidth=1.2,
    )

    ax.set_yticks(y)

    ax.set_yticklabels(
        labels,
        fontsize=13,
    )

    ax.tick_params(
        axis="x",
        labelsize=TICK_FONT,
    )

    ax.set_xlabel(
        r"Directional deformation $\eta=\log\lambda$",
        fontsize=LABEL_FONT,
    )

    ax.set_title(
        "Strongest sign-certain seasonal deformations",
        fontsize=TITLE_FONT,
        pad=12,
    )

    ax.grid(
        axis="x",
        alpha=0.25,
    )

    fig.subplots_adjust(
        left=0.46,
        right=0.97,
        top=0.90,
        bottom=0.11,
    )

    save_figure(
        fig,
        outdir,
        "figB10_season_directional_eta",
    )


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--results-dir",
        type=Path,
        default=Path(
            "results/experiment_B/"
            "meteostat_context_geometry_paper"
        ),
    )

    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    return p


def main():
    args = build_parser().parse_args()

    results = args.results_dir.resolve()

    outdir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else results / "figures"
    )

    required = {
        "reconfig":
            results / "posterior_edge_reconfiguration.csv",

        "direction":
            results / "directional_deformation_spectrum.csv",

        "modes":
            results / "posterior_edge_variable_modes.csv",

        "pcorr":
            results / "strongest_posterior_partial_correlations.csv",

        "uncertainty":
            results / "station_conditional_uncertainty.csv",

        "resistance":
            results / "variable_specific_effective_resistance.csv",
    }

    missing = [
        str(p)
        for p in required.values()
        if not p.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing Experiment B output files:\n  "
            + "\n  ".join(missing)
        )

    reconfig = pd.read_csv(
        required["reconfig"]
    )

    direction = pd.read_csv(
        required["direction"]
    )

    modes = pd.read_csv(
        required["modes"]
    )

    pcorr = pd.read_csv(
        required["pcorr"]
    )

    uncertainty = pd.read_csv(
        required["uncertainty"]
    )

    resistance = pd.read_csv(
        required["resistance"]
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save compact numerical summary used by the plots.
    summary = pairwise_summary(
        reconfig
    )

    summary.to_csv(
        outdir / "figure_pairwise_summary.csv",
        index=False,
    )

    figure_B1(
        reconfig,
        outdir,
    )

    figure_B2(
        reconfig,
        outdir,
    )

    figure_B3(
        reconfig,
        outdir,
    )

    figure_B4(
        reconfig,
        outdir,
    )

    figure_B5(
        modes,
        outdir,
    )

    figure_B6(
        direction,
        outdir,
    )

    figure_B7(
        pcorr,
        outdir,
    )

    figure_B8(
        uncertainty,
        outdir,
    )

    figure_B9(
        resistance,
        outdir,
    )

    figure_B10(
        direction,
        outdir,
    )

    print(
        f"Experiment B figures written to: {outdir}"
    )

    print("\nSaved PDF figures:")
    for p in sorted(
        outdir.glob("figB*.pdf")
    ):
        print(" ", p.name)

    print("\nSaved editable Matplotlib .fig files:")
    for p in sorted(
        outdir.glob("figB*.fig")
    ):
        print(" ", p.name)


if __name__ == "__main__":
    main()
