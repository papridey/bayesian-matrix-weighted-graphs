"""
Diagnostic: why do the proposed mapped graph and independent-edge precision
give nearly identical patient-level performance?

Checks:
1. Within each outer fold:
       Spearman rank correlation between
           posterior graph weights w_bar_e
       and
           independent marginal precisions tau_e = 1 / Var(delta_e).

2. Pearson correlation between their log weights.

3. Rank differences edge by edge.

4. Spearman correlation between the resulting held-out patient scores:
       proposed_mapped_graph
       independent_edge_precision

5. Pooled and foldwise summaries.

Run:
    python3 -u diagnose_graph_vs_independent_precision.py
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr


# =============================================================================
# Paths
# =============================================================================

REPO = Path(
    "/Users/papridey/Documents/UCSC/ICLR_2027/"
    "gene_module_posterior_geometry"
)

RESULTS = (
    REPO
    / "results"
    / "experiment_E"
    / "five_score_ablation_paper"
)

OUTDIR = RESULTS / "graph_vs_independent_diagnostic"
OUTDIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Helpers
# =============================================================================

def safe_spearman(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)

    if len(x) < 2:
        return np.nan, np.nan

    rho, p = spearmanr(x, y)
    return float(rho), float(p)


def safe_pearson(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)

    if len(x) < 2:
        return np.nan, np.nan

    r, p = pearsonr(x, y)
    return float(r), float(p)


# =============================================================================
# 1. Edge-weight comparison within each fold
# =============================================================================

fold_rows = []
edge_rows = []

fold_dirs = sorted(
    p for p in RESULTS.glob("fold_*")
    if p.is_dir()
)

if len(fold_dirs) != 5:
    raise RuntimeError(
        f"Expected 5 fold directories, found {len(fold_dirs)}:\n"
        + "\n".join(str(p) for p in fold_dirs)
    )

for fd in fold_dirs:

    fold = int(fd.name.split("_")[-1])

    graph_path = fd / "posterior_mean_weights.csv"
    marginal_path = fd / "independent_edge_precision_audit.csv"

    if not graph_path.exists():
        raise FileNotFoundError(graph_path)

    if not marginal_path.exists():
        raise FileNotFoundError(marginal_path)

    graph = pd.read_csv(graph_path)
    marginal = pd.read_csv(marginal_path)

    required_graph = {
        "edge",
        "posterior_mean_weight",
    }
    required_marginal = {
        "edge",
        "independent_edge_train_variance",
        "independent_edge_precision",
    }

    if not required_graph.issubset(graph.columns):
        raise RuntimeError(
            f"{graph_path} missing columns "
            f"{required_graph - set(graph.columns)}"
        )

    if not required_marginal.issubset(marginal.columns):
        raise RuntimeError(
            f"{marginal_path} missing columns "
            f"{required_marginal - set(marginal.columns)}"
        )

    tab = graph.merge(
        marginal,
        on="edge",
        how="inner",
        validate="one_to_one",
    )

    if len(tab) != 10:
        raise RuntimeError(
            f"Fold {fold}: expected 10 matched edges, got {len(tab)}"
        )

    wg = tab["posterior_mean_weight"].to_numpy(float)
    wi = tab["independent_edge_precision"].to_numpy(float)

    if np.any(wg <= 0) or np.any(wi <= 0):
        raise RuntimeError(
            f"Fold {fold}: all edge weights must be positive."
        )

    # -------------------------------------------------------------
    # Rank correlations
    # -------------------------------------------------------------

    rho, rho_p = safe_spearman(wg, wi)

    log_r, log_r_p = safe_pearson(
        np.log(wg),
        np.log(wi),
    )

    # Rank 1 = strongest/largest precision.
    tab["graph_rank"] = (
        tab["posterior_mean_weight"]
        .rank(method="average", ascending=False)
    )

    tab["independent_rank"] = (
        tab["independent_edge_precision"]
        .rank(method="average", ascending=False)
    )

    tab["absolute_rank_difference"] = np.abs(
        tab["graph_rank"] - tab["independent_rank"]
    )

    mean_abs_rank_diff = float(
        tab["absolute_rank_difference"].mean()
    )

    max_abs_rank_diff = float(
        tab["absolute_rank_difference"].max()
    )

    top3_graph = set(
        tab.nlargest(3, "posterior_mean_weight")["edge"]
    )

    top3_ind = set(
        tab.nlargest(3, "independent_edge_precision")["edge"]
    )

    top3_overlap = len(top3_graph & top3_ind)

    fold_rows.append(
        {
            "fold": fold,
            "spearman_weight_rho": rho,
            "spearman_weight_p": rho_p,
            "pearson_log_weight_r": log_r,
            "pearson_log_weight_p": log_r_p,
            "mean_absolute_rank_difference": mean_abs_rank_diff,
            "max_absolute_rank_difference": max_abs_rank_diff,
            "top3_overlap": top3_overlap,
        }
    )

    tab.insert(0, "fold", fold)

    edge_rows.append(
        tab[
            [
                "fold",
                "edge",
                "posterior_mean_weight",
                "independent_edge_train_variance",
                "independent_edge_precision",
                "graph_rank",
                "independent_rank",
                "absolute_rank_difference",
            ]
        ]
    )


fold_summary = pd.DataFrame(fold_rows)
edgewise = pd.concat(edge_rows, ignore_index=True)

fold_summary.to_csv(
    OUTDIR / "fold_weight_rank_correlations.csv",
    index=False,
)

edgewise.to_csv(
    OUTDIR / "edge_weight_rank_comparison.csv",
    index=False,
)


# =============================================================================
# 2. Pooled edge-weight diagnostic
# =============================================================================
#
# The pooled 50-point correlation is useful descriptively, but the within-fold
# correlations above are the primary diagnostic because each fold has its own
# fitted graph and marginal precision scale.
# =============================================================================

pooled_weight_rho, pooled_weight_rho_p = safe_spearman(
    edgewise["posterior_mean_weight"],
    edgewise["independent_edge_precision"],
)

pooled_log_r, pooled_log_r_p = safe_pearson(
    np.log(edgewise["posterior_mean_weight"]),
    np.log(edgewise["independent_edge_precision"]),
)


# =============================================================================
# 3. Compare average edge ranks across folds
# =============================================================================

mean_edge = (
    edgewise
    .groupby("edge", as_index=False)
    .agg(
        mean_graph_weight=("posterior_mean_weight", "mean"),
        mean_independent_precision=("independent_edge_precision", "mean"),
        mean_graph_rank=("graph_rank", "mean"),
        mean_independent_rank=("independent_rank", "mean"),
        mean_absolute_rank_difference=(
            "absolute_rank_difference", "mean"
        ),
    )
)

mean_rank_rho, mean_rank_p = safe_spearman(
    mean_edge["mean_graph_rank"],
    mean_edge["mean_independent_rank"],
)

mean_edge = mean_edge.sort_values(
    "mean_graph_rank"
)

mean_edge.to_csv(
    OUTDIR / "mean_edge_rank_comparison.csv",
    index=False,
)


# =============================================================================
# 4. Patient-score rank comparison
# =============================================================================

oof_path = RESULTS / "outer_oof_predictions.csv"

if not oof_path.exists():
    raise FileNotFoundError(oof_path)

oof = pd.read_csv(oof_path)

graph_col = "scaled_proposed_mapped_graph"
ind_col = "scaled_independent_edge_precision"

for col in [graph_col, ind_col, "fold", "ood_label"]:
    if col not in oof.columns:
        raise RuntimeError(
            f"{oof_path} missing required column: {col}"
        )


# Overall patient ranking.
score_rho, score_rho_p = safe_spearman(
    oof[graph_col],
    oof[ind_col],
)

score_r, score_r_p = safe_pearson(
    oof[graph_col],
    oof[ind_col],
)


# Foldwise patient ranking.
score_fold_rows = []

for fold, df in oof.groupby("fold"):

    rho, p = safe_spearman(
        df[graph_col],
        df[ind_col],
    )

    r, rp = safe_pearson(
        df[graph_col],
        df[ind_col],
    )

    score_fold_rows.append(
        {
            "fold": int(fold),
            "n_test": len(df),
            "spearman_score_rho": rho,
            "spearman_score_p": p,
            "pearson_score_r": r,
            "pearson_score_p": rp,
        }
    )

score_fold_summary = pd.DataFrame(score_fold_rows)

score_fold_summary.to_csv(
    OUTDIR / "fold_patient_score_correlations.csv",
    index=False,
)


# =============================================================================
# 5. Summary
# =============================================================================

summary = {
    "n_folds": int(len(fold_dirs)),
    "n_edges_per_fold": 10,
    "n_fold_edge_pairs": int(len(edgewise)),

    "within_fold_weight_spearman_mean": float(
        fold_summary["spearman_weight_rho"].mean()
    ),
    "within_fold_weight_spearman_min": float(
        fold_summary["spearman_weight_rho"].min()
    ),
    "within_fold_weight_spearman_max": float(
        fold_summary["spearman_weight_rho"].max()
    ),

    "within_fold_log_weight_pearson_mean": float(
        fold_summary["pearson_log_weight_r"].mean()
    ),

    "mean_absolute_edge_rank_difference": float(
        edgewise["absolute_rank_difference"].mean()
    ),

    "mean_top3_overlap_out_of_3": float(
        fold_summary["top3_overlap"].mean()
    ),

    "pooled_50_edge_weight_spearman": pooled_weight_rho,
    "pooled_50_edge_weight_spearman_p": pooled_weight_rho_p,

    "pooled_50_log_weight_pearson": pooled_log_r,
    "pooled_50_log_weight_pearson_p": pooled_log_r_p,

    "mean_edge_rank_spearman_across_10_edges": mean_rank_rho,
    "mean_edge_rank_spearman_p": mean_rank_p,

    "pooled_patient_score_spearman": score_rho,
    "pooled_patient_score_spearman_p": score_rho_p,

    "pooled_patient_score_pearson": score_r,
    "pooled_patient_score_pearson_p": score_r_p,

    "fold_patient_score_spearman_mean": float(
        score_fold_summary["spearman_score_rho"].mean()
    ),
    "fold_patient_score_spearman_min": float(
        score_fold_summary["spearman_score_rho"].min()
    ),
    "fold_patient_score_spearman_max": float(
        score_fold_summary["spearman_score_rho"].max()
    ),
}

with open(
    OUTDIR / "graph_vs_independent_summary.json",
    "w",
) as f:
    json.dump(summary, f, indent=2)


# =============================================================================
# Console report
# =============================================================================

print("\n" + "=" * 78)
print("GRAPH WEIGHTS VS INDEPENDENT-EDGE PRECISIONS")
print("=" * 78)

print(
    fold_summary[
        [
            "fold",
            "spearman_weight_rho",
            "pearson_log_weight_r",
            "mean_absolute_rank_difference",
            "top3_overlap",
        ]
    ].to_string(index=False)
)

print("\nWithin-fold Spearman rho:")
print(
    f"  mean = "
    f"{fold_summary['spearman_weight_rho'].mean():.4f}"
)
print(
    f"  range = "
    f"[{fold_summary['spearman_weight_rho'].min():.4f}, "
    f"{fold_summary['spearman_weight_rho'].max():.4f}]"
)

print("\nPooled 50 fold-edge pairs:")
print(
    f"  Spearman rho = {pooled_weight_rho:.4f}"
)
print(
    f"  Pearson r on log weights = {pooled_log_r:.4f}"
)

print("\nMean edge ranks across folds:")
print(
    f"  Spearman rho = {mean_rank_rho:.4f}"
)

print("\n" + "=" * 78)
print("PATIENT SCORE RANKING")
print("=" * 78)

print(score_fold_summary.to_string(index=False))

print("\nPooled held-out patients:")
print(
    f"  Spearman(graph, independent) = {score_rho:.6f}"
)
print(
    f"  Pearson(graph, independent)  = {score_r:.6f}"
)

print("\nOutputs:")
print(OUTDIR)