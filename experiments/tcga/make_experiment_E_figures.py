#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Make Experiment E figures from the NEW scalar mapped-edge outer-crossfit run.

No posterior fitting or MCMC is rerun.

Required files in --results-dir
--------------------------------
outer_main_paper_metrics.csv
outer_fold_metrics.csv
outer_conformal_alpha_sensitivity.csv
outer_oof_predictions.csv

Default input
-------------
results/experiment_E/scalar_outer_crossfit_paper

Default output
--------------
<results-dir>/figures/

Figures
-------
E1  Pooled out-of-fold ROC and precision-recall curves.
E2  Conformal operating-point sensitivity versus alpha.
E3  Foldwise stability of AUROC/AUPRC.
E4  Out-of-fold structural-score and conformal-p-value distributions.

Interpretation
--------------
ER-positive is the reference / in-distribution population (label 0).
ER-negative is the contrasting population (label 1).

The ROC/PR curves use the continuous, fold-robustly-scaled mapped-precision
energy. The alpha-sensitivity figure uses the fold-specific conformal p-values.
These are deliberately kept separate: AUROC/AUPRC evaluate ranking over all
thresholds, whereas TPR/FPR describe a particular alarm level.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# Publication defaults
# ---------------------------------------------------------------------

BASE_FONT = 20
TITLE_FONT = 22
LABEL_FONT = 20
TICK_FONT = 20
LEGEND_FONT = 20
ANNOTATION_FONT = 18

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

def save_figure(fig, outdir: Path, stem: str) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(outdir / f"{stem}.png", dpi=600, bbox_inches="tight")
    with open(outdir / f"{stem}.fig", "wb") as f:
        pickle.dump(fig, f, protocol=pickle.HIGHEST_PROTOCOL)
    plt.close(fig)


def require_columns(df: pd.DataFrame, cols, name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{name} is missing required columns: {missing}")


def empirical_roc_curve(y_true, scores):
    """
    Exact empirical ROC points with ER-negative as positive class.
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)

    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    s = s[order]

    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)

    # Keep endpoints after each distinct score threshold.
    distinct = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]
    tp = tp[distinct]
    fp = fp[distinct]

    p = np.sum(y == 1)
    n = np.sum(y == 0)

    tpr = np.r_[0.0, tp / p, 1.0]
    fpr = np.r_[0.0, fp / n, 1.0]

    # Remove accidental duplicate terminal point.
    keep = np.r_[True, np.logical_or(np.diff(fpr) != 0, np.diff(tpr) != 0)]
    return fpr[keep], tpr[keep]


def empirical_pr_curve(y_true, scores):
    """
    Empirical precision-recall points for ER-negative as positive class.
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)

    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    s = s[order]

    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)

    distinct = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]
    tp = tp[distinct]
    fp = fp[distinct]

    p = np.sum(y == 1)
    recall = tp / p
    precision = tp / np.maximum(tp + fp, 1)

    # Standard display starts at recall 0 with precision 1.
    recall = np.r_[0.0, recall]
    precision = np.r_[1.0, precision]
    return recall, precision


def prevalence(y_true):
    y = np.asarray(y_true, dtype=int)
    return float(np.mean(y == 1))


# ---------------------------------------------------------------------
# Figure E1: ROC + PR
# ---------------------------------------------------------------------

def figure_E1(main, oof, outdir):
    y = oof["ood_label"].to_numpy(int)
    score = oof["scaled_mapped_precision_energy"].to_numpy(float)

    fpr, tpr = empirical_roc_curve(y, score)
    recall, precision = empirical_pr_curve(y, score)

    auc = float(main.iloc[0]["pooled_auroc"])
    auc_lo = float(main.iloc[0]["pooled_auroc_ci95_low"])
    auc_hi = float(main.iloc[0]["pooled_auroc_ci95_high"])

    ap = float(main.iloc[0]["pooled_auprc"])
    ap_lo = float(main.iloc[0]["pooled_auprc_ci95_low"])
    ap_hi = float(main.iloc[0]["pooled_auprc_ci95_high"])
    prev = prevalence(y)

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8))

    ax = axes[0]
    ax.plot(fpr, tpr, linewidth=2.2)
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False-positive rate (ER+)")
    ax.set_ylabel("True-positive rate (ER−)")
    ax.set_title("Out-of-fold ROC")
    ax.grid(alpha=0.25)
    ax.text(
        0.98,
        0.04,
        f"AUROC = {auc:.3f}\n95% CI [{auc_lo:.3f}, {auc_hi:.3f}]",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=ANNOTATION_FONT,
    )

    ax = axes[1]
    ax.step(recall, precision, where="post", linewidth=2.2)
    ax.axhline(prev, linestyle="--", linewidth=1.2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Recall for ER−")
    ax.set_ylabel("Precision for ER−")
    ax.set_title("Out-of-fold precision–recall")
    ax.grid(alpha=0.25)
    ax.text(
        0.98,
        0.04,
        (
            f"AUPRC = {ap:.3f}\n"
            f"95% CI [{ap_lo:.3f}, {ap_hi:.3f}]\n"
            f"ER− prevalence = {prev:.3f}"
        ),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=ANNOTATION_FONT,
    )

    fig.tight_layout()
    save_figure(fig, outdir, "figE1_oof_roc_pr")


# ---------------------------------------------------------------------
# Figure E2: alpha sensitivity
# ---------------------------------------------------------------------

def figure_E2(main, alpha_df, outdir):
    a = alpha_df.sort_values("alpha").copy()
    primary_alpha = float(main.iloc[0]["primary_alpha"])

    fig, ax = plt.subplots(figsize=(7.4, 5.2))

    ax.plot(
        a["alpha"],
        a["tpr"],
        marker="o",
        linewidth=2.2,
        label="TPR: ER− detected",
    )
    ax.plot(
        a["alpha"],
        a["fpr"],
        marker="o",
        linewidth=2.2,
        label="FPR: ER+ flagged",
    )

    # Reference line: realized FPR equal to nominal alpha.
    ax.plot(
        a["alpha"],
        a["alpha"],
        linestyle="--",
        linewidth=1.2,
        label="Nominal alpha",
    )

    ax.axvline(primary_alpha, linestyle=":", linewidth=1.4)

    hit = a[np.isclose(a["alpha"], primary_alpha)]
    if len(hit):
        r = hit.iloc[0]
        ax.annotate(
            (
                f"alpha={primary_alpha:.2f}\n"
                f"TPR={r['tpr']:.3f}\n"
                f"FPR={r['fpr']:.3f}"
            ),
            xy=(primary_alpha, float(r["tpr"])),
            xytext=(primary_alpha + 0.025, float(r["tpr"]) + 0.11),
            arrowprops={"arrowstyle": "->"},
            fontsize=ANNOTATION_FONT,
        )

    ax.set_xlabel(r"Conformal alarm level $\alpha$")
    ax.set_ylabel("Empirical rate")
    ax.set_title("Operating-point sensitivity")
    ax.set_ylim(0, 0.68)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    fig.tight_layout()
    save_figure(fig, outdir, "figE2_conformal_alpha_sensitivity")


# ---------------------------------------------------------------------
# Figure E3: foldwise ranking stability
# ---------------------------------------------------------------------

def figure_E3(main, fold, outdir):
    g = fold.sort_values("fold").copy()
    pooled_auc = float(main.iloc[0]["pooled_auroc"])
    pooled_ap = float(main.iloc[0]["pooled_auprc"])

    fig, ax = plt.subplots(figsize=(7.8, 5.1))

    ax.plot(
        g["fold"],
        g["auroc"],
        marker="o",
        linewidth=2.0,
        label="AUROC",
    )
    ax.plot(
        g["fold"],
        g["auprc"],
        marker="o",
        linewidth=2.0,
        label="AUPRC",
    )

    ax.axhline(
        pooled_auc,
        linestyle="--",
        linewidth=1.2,
        label=f"Pooled AUROC = {pooled_auc:.3f}",
    )
    ax.axhline(
        pooled_ap,
        linestyle=":",
        linewidth=1.4,
        label=f"Pooled AUPRC = {pooled_ap:.3f}",
    )

    ax.set_xticks(g["fold"].astype(int))
    ax.set_xlabel("Outer fold")
    ax.set_ylabel("Ranking metric")
    ax.set_title("Outer-fold stability")
    ax.set_ylim(0.35, 0.88)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=2)

    fig.tight_layout()
    save_figure(fig, outdir, "figE3_foldwise_ranking_stability")


# ---------------------------------------------------------------------
# Figure E4: score and conformal-p-value distributions
# ---------------------------------------------------------------------

def figure_E4(main, oof, outdir):
    groups = ["ER-positive", "ER-negative"]
    score_data = [
        oof.loc[oof["er_context"] == g, "scaled_mapped_precision_energy"].to_numpy()
        for g in groups
    ]
    p_data = [
        oof.loc[oof["er_context"] == g, "conformal_pvalue"].to_numpy()
        for g in groups
    ]
    alpha = float(main.iloc[0]["primary_alpha"])

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8))

    ax = axes[0]
    ax.boxplot(
        score_data,
        tick_labels=["ER+", "ER−"],
        showfliers=False,
        widths=0.55,
    )
    ax.set_ylabel("Scaled mapped-precision energy")
    ax.set_title("Out-of-fold structural score")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    ax.boxplot(
        p_data,
        tick_labels=["ER+", "ER−"],
        showfliers=False,
        widths=0.55,
    )
    ax.axhline(alpha, linestyle="--", linewidth=1.3)
    ax.set_ylabel("Conformal p-value")
    ax.set_title("Compatibility with ER+ reference")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25)
    ax.text(
        0.98,
        alpha + 0.025,
        rf"alarm if $p\leq {alpha:.2f}$",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=ANNOTATION_FONT,
    )

    fig.tight_layout()
    save_figure(fig, outdir, "figE4_oof_score_and_pvalue")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/experiment_E/scalar_outer_crossfit_paper"),
    )
    p.add_argument("--output-dir", type=Path, default=None)
    return p


def main():
    args = build_parser().parse_args()
    results = args.results_dir.resolve()
    outdir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else results / "figures"
    )

    paths = {
        "main": results / "outer_main_paper_metrics.csv",
        "fold": results / "outer_fold_metrics.csv",
        "alpha": results / "outer_conformal_alpha_sensitivity.csv",
        "oof": results / "outer_oof_predictions.csv",
    }

    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing Experiment E files:\n  " + "\n  ".join(missing)
        )

    main_df = pd.read_csv(paths["main"])
    fold_df = pd.read_csv(paths["fold"])
    alpha_df = pd.read_csv(paths["alpha"])
    oof_df = pd.read_csv(paths["oof"])

    require_columns(
        main_df,
        [
            "primary_alpha",
            "pooled_auroc",
            "pooled_auroc_ci95_low",
            "pooled_auroc_ci95_high",
            "pooled_auprc",
            "pooled_auprc_ci95_low",
            "pooled_auprc_ci95_high",
        ],
        "outer_main_paper_metrics.csv",
    )
    require_columns(
        fold_df,
        ["fold", "auroc", "auprc"],
        "outer_fold_metrics.csv",
    )
    require_columns(
        alpha_df,
        ["alpha", "tpr", "fpr", "precision", "specificity"],
        "outer_conformal_alpha_sensitivity.csv",
    )
    require_columns(
        oof_df,
        [
            "er_context",
            "ood_label",
            "scaled_mapped_precision_energy",
            "conformal_pvalue",
        ],
        "outer_oof_predictions.csv",
    )

    # Numerical consistency audits.
    if len(main_df) != 1:
        raise RuntimeError("Expected exactly one pooled metrics row.")
    if len(oof_df) != int(main_df.iloc[0]["n_oof_total"]):
        raise RuntimeError("OOF row count disagrees with pooled metrics.")
    if oof_df["cohort_index"].duplicated().any():
        raise RuntimeError("OOF predictions contain duplicate patients.")

    outdir.mkdir(parents=True, exist_ok=True)

    # Save a compact figure-summary table for manuscript drafting.
    summary_rows = []
    for group in ["ER-positive", "ER-negative"]:
        g = oof_df[oof_df["er_context"] == group]
        summary_rows.append(
            {
                "group": group,
                "n": len(g),
                "score_mean": g["scaled_mapped_precision_energy"].mean(),
                "score_median": g["scaled_mapped_precision_energy"].median(),
                "score_q25": g["scaled_mapped_precision_energy"].quantile(0.25),
                "score_q75": g["scaled_mapped_precision_energy"].quantile(0.75),
                "pvalue_median": g["conformal_pvalue"].median(),
                "primary_alarm_rate": g["primary_alarm"].mean()
                if "primary_alarm" in g.columns else np.nan,
            }
        )
    pd.DataFrame(summary_rows).to_csv(
        outdir / "figure_group_summary.csv",
        index=False,
    )

    figure_E1(main_df, oof_df, outdir)
    figure_E2(main_df, alpha_df, outdir)
    figure_E3(main_df, fold_df, outdir)
    figure_E4(main_df, oof_df, outdir)

    print(f"Experiment E figures written to: {outdir}")
    for p in sorted(outdir.glob("figE*.pdf")):
        print(" ", p.name)


if __name__ == "__main__":
    main()
