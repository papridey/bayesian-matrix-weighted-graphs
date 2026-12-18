"""
run_experiment_A_native_competitor_comparison.py
================================================

Native-method comparison extending the frozen Experiment A paper run.

The proposed method is NOT refit here.  Its exact saved Experiment A
product-AIRM ConeMALA posterior samples are reused.

Competitors
-----------
DWW14:
    Fused Joint Graphical Lasso (FGL), fitted with the native R `JGL` package.
    Hyperparameters are selected by validation Gaussian NLL without using
    data-generating truth.

Flury84:
    Common Principal Components (CPC), fitted by profiled Gaussian maximum
    likelihood on the changed edge's d=3 multivariate contrast.

PSV15:
    The identical Experiment A train/validation/test data are exported to
    MATLAB .mat files for the authors' native `multiGGM` MCMC.  This script
    deliberately does not replace PSV15 by a homemade approximation.

Comparison philosophy
---------------------
The methods are compared where each is naturally competitive rather than
forcing all methods into one common parameterization.

* Proposed vs DWW14:
    context-specific precision recovery, delta-Q recovery, held-out Gaussian
    NLL, and differential node-pair localization.

* Proposed vs Flury84:
    changed-edge contrast covariance recovery, covariance-change recovery,
    held-out edge-contrast NLL, and leading-axis rotation recovery.

* PSV15:
    export identical data for its native Bayesian multiple-GGM procedure.

Because each competitor uses its own native inference procedure, this study
compares complete statistical procedures.  Performance differences should not
be attributed solely to model parameterization.

Repository placement
--------------------
Save this file under

    experiments/controlled_change/
        run_experiment_A_native_competitor_comparison.py

NOT under src/.  The src/ directory contains reusable model/sampler machinery;
this file is an experiment driver.

Examples
--------
Pilot benchmark, D*=1 only:

    python3 -u experiments/controlled_change/\
run_experiment_A_native_competitor_comparison.py --profile pilot

Full paper grid:

    python3 -u experiments/controlled_change/\
run_experiment_A_native_competitor_comparison.py --profile paper

Dependencies
------------
Python:
    numpy pandas scipy scikit-learn

DWW14 native FGL:
    R + JGL package

If JGL is not available from CRAN for the local R version, install the
authors' package from GitHub in R, e.g.

    remotes::install_github("patrickjdanaher/JGL-package")
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from numpy.linalg import norm
from scipy.io import savemat
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score


Array = np.ndarray
Edge = Tuple[int, int]

BUILD_ID = "EXPERIMENT_A_NATIVE_COMPETITORS_V3_20260905"

DEFAULT_SEEDS = (11, 22, 33, 44, 55)
DEFAULT_N_GRID = (200, 500, 1000)
DEFAULT_FAMILIES = ("sparse", "orientation")
PILOT_EFFECTS = (1.0,)
PAPER_EFFECTS = (0.50, 0.75, 1.00, 1.50)

EVAL_SEED_OFFSET = 8_000_000

# Data-adaptive multiplier grids for native FGL validation tuning.
#FGL_L1_MULT = (0.01, 0.03, 0.08, 0.20, 0.50)
#FGL_L2_MULT = (0.01, 0.03, 0.08, 0.20, 0.50)

FGL_L1_MULT = (
    0.0,
    0.001,
    0.003,
    0.01,
    0.03,
    0.08,
)

FGL_L2_MULT = (
    0.0,
    0.003,
    0.01,
    0.03,
    0.08,
    0.20,
    0.50,
    1.00,
)

# =============================================================================
# Generic helpers
# =============================================================================


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(dict(payload)), handle, indent=2)


def read_json(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def import_from_path(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def find_repo_root(start: Path) -> Path:
    start = start.resolve()
    for candidate in (start, *start.parents):
        if (
            candidate / "src" / "gene_module_conemala_core.py"
        ).exists() and (
            candidate
            / "experiments"
            / "controlled_change"
            / "run_experiment_A_controlled_change.py"
        ).exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate repository root containing "
        "src/gene_module_conemala_core.py and "
        "experiments/controlled_change/run_experiment_A_controlled_change.py."
    )


def derived_seed(*values: int) -> int:
    seq = np.random.SeedSequence([int(v) for v in values])
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def safe_float_tag(x: float) -> str:
    """Exact tag convention used by Experiment A."""
    text = f"{float(x):.2f}"
    return text.replace("-", "m").replace(".", "p")


def condition_tag(family: str, effect: float) -> str:
    return f"{family}_D{safe_float_tag(effect)}"


def empirical_cov_ml_zero_mean(x: Array, core) -> Array:
    """Experiment A has a known zero-mean Gaussian working model."""
    x = np.asarray(x, dtype=float)
    return core.sym(x.T @ x / len(x))


def gaussian_nll_precision(x: Array, q: Array, core) -> float:
    s = empirical_cov_ml_zero_mean(x, core)
    p = q.shape[0]
    return float(
        0.5
        * (
            p * np.log(2.0 * np.pi)
            - core.spd_logdet(q)
            + np.trace(s @ q)
        )
    )


def gaussian_nll_cov(x: Array, sigma: Array, core) -> float:
    return gaussian_nll_precision(x, core.spd_inverse(sigma), core)


def relative_fro(a: Array, b: Array) -> float:
    return float(norm(a - b, "fro") / max(norm(b, "fro"), 1e-14))


# =============================================================================
# Frozen Experiment A audit and loading
# =============================================================================


def audit_frozen_experiment_a(
    experiment_a_results: Path,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    config_path = experiment_a_results / "experiment_config.json"
    summary_path = experiment_a_results / "experiment_summary.json"

    if not config_path.exists():
        raise FileNotFoundError(config_path)
    if not summary_path.exists():
        raise FileNotFoundError(summary_path)

    cfg = read_json(config_path)
    summary = read_json(summary_path)

    expected = {
        "sample_sizes": [200, 500, 1000],
        "effect_sizes": [0.5, 0.75, 1.0, 1.5],
        "families": ["sparse", "orientation"],
        "rho": 0.5,
        "nu": 5.0,
        "psi_scale": 0.2,
        "truth_scale": 1.0,
        "n_chains": 4,
        "burn_in": 4000,
        "retained": 12000,
        "thin": 10,
        "h_at_200": 0.008,
        "dataset_seeds": [11, 22, 33, 44, 55],
    }

    for key, value in expected.items():
        if cfg.get(key) != value:
            raise RuntimeError(
                f"Frozen Experiment A mismatch for {key}: "
                f"{cfg.get(key)!r} != {value!r}"
            )

    diagnostics = summary.get("diagnostics", {})
    if (
        diagnostics.get("condition_runs_passing") != 165
        or diagnostics.get("condition_runs_total") != 165
    ):
        raise RuntimeError(
            "Expected frozen paper run to report 165/165 conditions "
            "passing the diagnostic gate."
        )

    return cfg, summary


def condition_dir(
    experiment_a_results: Path,
    seed: int,
    n_obs: int,
    condition: str,
) -> Path:
    return (
        experiment_a_results
        / f"seed_{int(seed)}"
        / f"n_{int(n_obs)}"
        / f"condition_{condition}"
    )


def load_experiment_a_fit(
    experiment_a_results: Path,
    core,
    frozen_cfg: Mapping[str, object],
    seed: int,
    n_obs: int,
    condition: str,
) -> Dict[str, object]:
    d = condition_dir(experiment_a_results, seed, n_obs, condition)

    truth_path = d / "truth_and_data.npz"
    samples_path = d / "posterior_samples.npz"
    summary_path = d / "condition_summary.json"

    for path in (truth_path, samples_path, summary_path):
        if not path.exists():
            raise FileNotFoundError(path)

    with np.load(truth_path, allow_pickle=False) as saved:
        w_true = np.asarray(saved["W_true"], dtype=float)
        y = np.asarray(saved["Y"], dtype=float)
        q_true = np.asarray(saved["Q_true"], dtype=float)

    with np.load(samples_path, allow_pickle=False) as saved:
        samples_by_chain = np.asarray(
            saved["samples_by_chain"],
            dtype=float,
        )

    summary = read_json(summary_path)
    gate = summary.get("diagnostics", {}).get("gate_pass")
    if gate is not True:
        raise RuntimeError(f"Diagnostic gate failed or missing for {d}")

    pooled = samples_by_chain.reshape(
        -1,
        core.E,
        core.D,
        core.D,
    )
    w_postmean = np.mean(pooled, axis=0)

    edge_ops = core.make_edge_operators(
        core.MODULE_EDGES,
        core.M,
        core.D,
    )
    q_postmean = core.precision_from_weights(
        w_postmean,
        edge_ops,
        float(frozen_cfg["rho"]),
    )

    return {
        "dir": d,
        "W_true": w_true,
        "Y": y,
        "Q_true": q_true,
        "samples_by_chain": samples_by_chain,
        "W_postmean": w_postmean,
        "Q_postmean": q_postmean,
        "summary": summary,
    }


def _bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes"})
    )


def changed_edge_for(
    experiment_a_results: Path,
    core,
    seed: int,
    condition: str,
) -> Tuple[int, Edge, str]:
    path = experiment_a_results / f"seed_{seed}" / "truth_manifest.csv"
    if not path.exists():
        raise FileNotFoundError(path)

    manifest = pd.read_csv(path)
    changed = _bool_series(manifest["planted_changed"])

    g = manifest[
        (manifest["condition"] == condition)
        & changed
    ]

    if len(g) != 1:
        raise RuntimeError(
            f"Expected exactly one changed edge for seed={seed}, "
            f"condition={condition}; got {len(g)}."
        )

    eidx = int(g.iloc[0]["edge_index"])
    return eidx, core.MODULE_EDGES[eidx], str(g.iloc[0]["edge"])


# =============================================================================
# Fresh common validation / test data
# =============================================================================


def sample_from_precision(q: Array, n: int, rng, core) -> Array:
    chol = np.linalg.cholesky(core.sym(q))
    z = rng.standard_normal((int(n), q.shape[0]))
    return np.linalg.solve(chol.T, z.T).T


def evaluation_data(
    seed: int,
    n_obs: int,
    condition_index: int,
    q0: Array,
    q1: Array,
    n_validation: int,
    n_test: int,
    core,
) -> Dict[str, Array]:
    seeds = [
        derived_seed(
            EVAL_SEED_OFFSET,
            seed,
            n_obs,
            condition_index,
            k,
        )
        for k in range(4)
    ]

    return {
        "X0_val": sample_from_precision(
            q0,
            n_validation,
            np.random.default_rng(seeds[0]),
            core,
        ),
        "X1_val": sample_from_precision(
            q1,
            n_validation,
            np.random.default_rng(seeds[1]),
            core,
        ),
        "X0_test": sample_from_precision(
            q0,
            n_test,
            np.random.default_rng(seeds[2]),
            core,
        ),
        "X1_test": sample_from_precision(
            q1,
            n_test,
            np.random.default_rng(seeds[3]),
            core,
        ),
    }


# =============================================================================
# DWW14 native Fused Joint Graphical Lasso
# =============================================================================


def r_has_package(package: str) -> bool:
    if shutil.which("Rscript") is None:
        return False

    expression = (
        "quit(status=ifelse("
        f"requireNamespace('{package}', quietly=TRUE),0,1))"
    )
    result = subprocess.run(
        ["Rscript", "-e", expression],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return result.returncode == 0


def require_native_jgl() -> None:
    if shutil.which("Rscript") is None:
        raise RuntimeError(
            "Rscript is not available. Install R before running the "
            "native DWW14 FGL comparison."
        )
    if not r_has_package("JGL"):
        raise RuntimeError(
            "R is available, but the JGL package is not installed. "
            "Install the authors' JGL package in R before running this "
            "benchmark."
        )


def offdiag_scale(x0: Array, x1: Array, core) -> float:
    values = []
    for x in (x0, x1):
        s = empirical_cov_ml_zero_mean(x, core)
        off = np.abs(s - np.diag(np.diag(s)))
        values.append(float(np.max(off)))
    return max(max(values), 1e-4)


def fit_fgl_r_jgl(
    x0: Array,
    x1: Array,
    lambda1: float,
    lambda2: float,
    core,
) -> Tuple[Array, Array]:
    require_native_jgl()

    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)

        x0_path = temp / "x0.csv"
        x1_path = temp / "x1.csv"
        q0_path = temp / "q0.csv"
        q1_path = temp / "q1.csv"
        script_path = temp / "run_jgl.R"

        np.savetxt(x0_path, x0, delimiter=",")
        np.savetxt(x1_path, x1, delimiter=",")

        r_code = (
            "suppressPackageStartupMessages(library(JGL))\n"
            f'X0 <- as.matrix(read.csv("{x0_path}", header=FALSE))\n'
            f'X1 <- as.matrix(read.csv("{x1_path}", header=FALSE))\n'
            "fit <- JGL(\n"
            "  Y=list(X0, X1),\n"
            '  penalty="fused",\n'
            f"  lambda1={float(lambda1):.17g},\n"
            f"  lambda2={float(lambda2):.17g},\n"
            "  return.whole.theta=TRUE\n"
            ")\n"
            f'write.table(fit$theta[[1]], file="{q0_path}", '
            'sep=",", row.names=FALSE, col.names=FALSE)\n'
            f'write.table(fit$theta[[2]], file="{q1_path}", '
            'sep=",", row.names=FALSE, col.names=FALSE)\n'
        )
        script_path.write_text(r_code, encoding="utf-8")

        result = subprocess.run(
            ["Rscript", str(script_path)],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip())

        q0 = np.loadtxt(q0_path, delimiter=",")
        q1 = np.loadtxt(q1_path, delimiter=",")

    return core.sym(q0), core.sym(q1)


def tune_fgl(
    x0_train: Array,
    x1_train: Array,
    x0_validation: Array,
    x1_validation: Array,
    core,
) -> Tuple[
    Tuple[float, float, float, Array, Array],
    pd.DataFrame,
]:
    scale = offdiag_scale(x0_train, x1_train, core)

    rows: List[Dict[str, object]] = []
    best = None

    for lambda1_mult in FGL_L1_MULT:
        for lambda2_mult in FGL_L2_MULT:
            lambda1 = float(lambda1_mult * scale)
            lambda2 = float(lambda2_mult * scale)

            try:
                q0, q1 = fit_fgl_r_jgl(
                    x0_train,
                    x1_train,
                    lambda1,
                    lambda2,
                    core,
                )

                validation_nll = 0.5 * (
                    gaussian_nll_precision(
                        x0_validation,
                        q0,
                        core,
                    )
                    + gaussian_nll_precision(
                        x1_validation,
                        q1,
                        core,
                    )
                )

                rows.append(
                    {
                        "lambda1": lambda1,
                        "lambda2": lambda2,
                        "lambda1_mult": lambda1_mult,
                        "lambda2_mult": lambda2_mult,
                        "validation_nll": validation_nll,
                        "status": "ok",
                    }
                )

                if best is None or validation_nll < best[0]:
                    best = (
                        validation_nll,
                        lambda1,
                        lambda2,
                        q0,
                        q1,
                    )

            except Exception as error:
                rows.append(
                    {
                        "lambda1": lambda1,
                        "lambda2": lambda2,
                        "lambda1_mult": lambda1_mult,
                        "lambda2_mult": lambda2_mult,
                        "validation_nll": np.inf,
                        "status": f"FAIL:{error!r}",
                    }
                )

    grid = pd.DataFrame(rows)

    if best is None:
        failures = grid[["lambda1", "lambda2", "status"]]
        raise RuntimeError(
            "All FGL tuning fits failed.\n"
            + failures.to_string(index=False)
        )

    return best, grid


# =============================================================================
# Flury84 Common Principal Components
# =============================================================================


def rotvec_to_orthogonal(v: Array) -> Array:
    return Rotation.from_rotvec(np.asarray(v, dtype=float)).as_matrix()


def cpc_profile_objective(
    v: Array,
    covariances: Sequence[Array],
    sample_sizes: Sequence[int],
) -> float:
    u = rotvec_to_orthogonal(v)
    value = 0.0

    for covariance, n_obs in zip(covariances, sample_sizes):
        diagonal = np.diag(u.T @ covariance @ u)

        if np.any(diagonal <= 1e-12):
            return 1e100

        # With Lambda_c profiled out, the trace contribution is constant.
        value += int(n_obs) * float(np.sum(np.log(diagonal)))

    return float(value)


def fit_cpc(
    x0: Array,
    x1: Array,
    core,
    n_starts: int,
    seed: int,
) -> Tuple[Array, Array, Array, object]:
    s0 = empirical_cov_ml_zero_mean(x0, core)
    s1 = empirical_cov_ml_zero_mean(x1, core)

    rng = np.random.default_rng(seed)

    starts = [np.zeros(3)]
    starts.extend(
        rng.uniform(-np.pi, np.pi, size=3)
        for _ in range(max(int(n_starts) - 1, 0))
    )

   
    successful = []

    for x_initial in starts:
        result = minimize(
            cpc_profile_objective,
            x_initial,
            args=(
                [s0, s1],
                [len(x0), len(x1)],
            ),
            method="L-BFGS-B",
            bounds=[(-np.pi, np.pi)] * 3,
            options={
                "maxiter": 4000,
                "ftol": 1e-13,
            },
        )

        if result.success and np.isfinite(result.fun):
            successful.append(result)

    if not successful:
        raise RuntimeError(
            "All CPC optimization starts failed."
        )

    best = min(
        successful,
        key=lambda result: result.fun,
    )

    u = rotvec_to_orthogonal(best.x)

    lambda0 = np.diag(u.T @ s0 @ u)
    lambda1 = np.diag(u.T @ s1 @ u)

    covariance0 = core.sym(u @ np.diag(lambda0) @ u.T)
    covariance1 = core.sym(u @ np.diag(lambda1) @ u.T)

    return covariance0, covariance1, u, best


def edge_contrast(
    x: Array,
    edge_index: int,
    core,
) -> Array:
    i, j = core.MODULE_EDGES[int(edge_index)]
    d = core.D

    return (
        x[:, i * d : (i + 1) * d]
        - x[:, j * d : (j + 1) * d]
    )


def implied_contrast_covariance(
    q: Array,
    edge_index: int,
    core,
    edge_ops: Sequence[Array],
) -> Array:
    sigma = core.spd_inverse(q)
    b = edge_ops[int(edge_index)]
    return core.sym(b.T @ sigma @ b)


def leading_axis(a: Array) -> Array:
    eigenvalues, eigenvectors = np.linalg.eigh(a)
    return eigenvectors[:, int(np.argmax(eigenvalues))]


def sign_invariant_axis_angle_deg(
    u: Array,
    v: Array,
) -> float:
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)

    u = u / norm(u)
    v = v / norm(v)

    cosine = np.clip(
        abs(float(u @ v)),
        0.0,
        1.0,
    )

    return float(np.degrees(np.arccos(cosine)))


# =============================================================================
# Differential node-pair localization
# =============================================================================


def all_node_pairs(m: int) -> List[Edge]:
    return [
        (i, j)
        for i in range(m)
        for j in range(i + 1, m)
    ]


def q_block(
    q: Array,
    pair: Edge,
    d: int,
) -> Array:
    i, j = pair
    return q[
        i * d : (i + 1) * d,
        j * d : (j + 1) * d,
    ]


def block_change_scores(
    q0: Array,
    q1: Array,
    pairs: Sequence[Edge],
    d: int,
) -> Dict[Edge, float]:
    return {
        pair: float(
            norm(
                q_block(q1, pair, d)
                - q_block(q0, pair, d),
                "fro",
            )
        )
        for pair in pairs
    }


def rank_metrics(
    scores: Mapping[Edge, float],
    changed_pair: Edge,
    pairs: Sequence[Edge],
) -> Dict[str, float]:
    """
    Rank 1 = largest change score.

    IMPORTANT:
    Average tied rank is used.  This fixes the earlier issue where deterministic
    sorting could assign a nominal rank such as 2 to an edge tied with several
    zero-change FGL blocks even though AUROC correctly treated the tie as 0.5.
    """
    changed_pair = tuple(sorted(changed_pair))
    values = np.asarray(
        [scores[pair] for pair in pairs],
        dtype=float,
    )
    labels = np.asarray(
        [int(pair == changed_pair) for pair in pairs],
        dtype=int,
    )

    ranks = rankdata(
        -values,
        method="average",
    )
    changed_rank = float(ranks[labels == 1][0])

    return {
        "rank_average_ties": changed_rank,
        "auroc": float(
            roc_auc_score(labels, values)
        ),
        # This is average precision (AP); the legacy key ``auprc`` is kept
        # so previously generated result tables remain compatible.
        "auprc": float(
            average_precision_score(labels, values)
        ),
    }


# =============================================================================
# Aggregation
# =============================================================================


def summarize(
    dataframe: pd.DataFrame,
    group_columns: Sequence[str],
    metric_columns: Sequence[str],
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []

    for keys, group in dataframe.groupby(
        list(group_columns),
        dropna=False,
    ):
        if not isinstance(keys, tuple):
            keys = (keys,)

        row: Dict[str, object] = dict(
            zip(group_columns, keys)
        )
        row["n_replicates"] = int(len(group))

        for metric in metric_columns:
            values = pd.to_numeric(
                group[metric],
                errors="coerce",
            )
            row[f"{metric}_mean"] = float(
                values.mean()
            )
            row[f"{metric}_sd"] = (
                float(values.std(ddof=1))
                if len(values) > 1
                else float("nan")
            )

        rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
# PSV15 export
# =============================================================================


def export_psv15_case(
    output_dir: Path,
    name: str,
    base: Mapping[str, object],
    candidate: Mapping[str, object],
    evaluation: Mapping[str, Array],
    edge_index: int,
    core,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name}.mat"

    savemat(
        path,
        {
            "X0_train": np.asarray(base["Y"], dtype=float),
            "X1_train": np.asarray(candidate["Y"], dtype=float),
            "X0_val": evaluation["X0_val"],
            "X1_val": evaluation["X1_val"],
            "X0_test": evaluation["X0_test"],
            "X1_test": evaluation["X1_test"],
            "Q0_true": np.asarray(base["Q_true"], dtype=float),
            "Q1_true": np.asarray(candidate["Q_true"], dtype=float),
            "W0_true": np.asarray(base["W_true"], dtype=float),
            "W1_true": np.asarray(candidate["W_true"], dtype=float),
            "edges_zero_based": np.asarray(
                core.MODULE_EDGES,
                dtype=int,
            ),
            "changed_edge_index_one_based": np.array(
                [[int(edge_index) + 1]]
            ),
            "m": np.array([[core.M]]),
            "d": np.array([[core.D]]),
        },
    )

    return path


# =============================================================================
# End-to-end comparison
# =============================================================================


def run_native_competitor_comparison(
    *,
    repo_root: Path,
    profile: str = "pilot",
    output_dir: Path | None = None,
    n_validation: int = 500,
    n_test: int = 2000,
    export_psv15: bool = True,
) -> Dict[str, pd.DataFrame]:
    repo_root = Path(repo_root).resolve()

    core_path = (
        repo_root
        / "src"
        / "gene_module_conemala_core.py"
    )
    experiment_a_driver = (
        repo_root
        / "experiments"
        / "controlled_change"
        / "run_experiment_A_controlled_change.py"
    )
    experiment_a_results = (
        repo_root
        / "results"
        / "experiment_A"
        / "controlled_structural_change_v2"
        / "paper"
    )

    if not core_path.exists():
        raise FileNotFoundError(core_path)
    if not experiment_a_driver.exists():
        raise FileNotFoundError(experiment_a_driver)
    if not experiment_a_results.exists():
        raise FileNotFoundError(experiment_a_results)

    core = import_from_path(
        "gene_module_conemala_core",
        core_path,
    )

    frozen_cfg, frozen_summary = audit_frozen_experiment_a(
        experiment_a_results
    )

    if profile == "pilot":
        effects = PILOT_EFFECTS
        cpc_n_starts = 12
    elif profile == "paper":
        effects = PAPER_EFFECTS
        cpc_n_starts = 30
    else:
        raise ValueError("profile must be 'pilot' or 'paper'")

    seeds = DEFAULT_SEEDS
    n_grid = DEFAULT_N_GRID
    families = DEFAULT_FAMILIES

    if output_dir is None:
        output_dir = (
            repo_root
            / "results"
            / "experiment_A"
            / "native_competitor_comparison"
            / profile
        )
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    require_native_jgl()

    edge_ops = core.make_edge_operators(
        core.MODULE_EDGES,
        core.M,
        core.D,
    )

    scaffold = [
        tuple(sorted(edge))
        for edge in core.MODULE_EDGES
    ]
    all_pairs = all_node_pairs(core.M)

    global_rows: List[Dict[str, object]] = []
    localization_rows: List[Dict[str, object]] = []
    cpc_rows: List[Dict[str, object]] = []
    fgl_tuning_frames: List[pd.DataFrame] = []
    psv_manifest_rows: List[Dict[str, object]] = []

    case_counter = 0

    for family in families:
        for effect in effects:
            condition = condition_tag(
                family,
                effect,
            )

            for seed in seeds:
                for n_obs in n_grid:
                    case_counter += 1

                    print(
                        f"[{case_counter}] "
                        f"{family} D={effect:g} "
                        f"seed={seed} n={n_obs}",
                        flush=True,
                    )

                    base = load_experiment_a_fit(
                        experiment_a_results,
                        core,
                        frozen_cfg,
                        seed,
                        n_obs,
                        "C0_baseline",
                    )
                    candidate = load_experiment_a_fit(
                        experiment_a_results,
                        core,
                        frozen_cfg,
                        seed,
                        n_obs,
                        condition,
                    )

                    (
                        edge_index,
                        changed_pair,
                        changed_label,
                    ) = changed_edge_for(
                        experiment_a_results,
                        core,
                        seed,
                        condition,
                    )

                    evaluation = evaluation_data(
                        seed,
                        n_obs,
                        edge_index,
                        base["Q_true"],
                        candidate["Q_true"],
                        n_validation,
                        n_test,
                        core,
                    )

                    # ---------------------------------------------------------
                    # Proposed method: exact saved Experiment A ConeMALA fit.
                    # ---------------------------------------------------------
                    q0_proposed = np.asarray(
                        base["Q_postmean"],
                        dtype=float,
                    )
                    q1_proposed = np.asarray(
                        candidate["Q_postmean"],
                        dtype=float,
                    )

                    # ---------------------------------------------------------
                    # DWW14 native FGL.
                    # ---------------------------------------------------------
                    (
                        best_fgl,
                        tuning_grid,
                    ) = tune_fgl(
                        base["Y"],
                        candidate["Y"],
                        evaluation["X0_val"],
                        evaluation["X1_val"],
                        core,
                    )

                    (
                        _,
                        lambda1,
                        lambda2,
                        q0_fgl,
                        q1_fgl,
                    ) = best_fgl

                    tuning_grid = tuning_grid.copy()
                    tuning_grid["family"] = family
                    tuning_grid["effect"] = effect
                    tuning_grid["seed"] = seed
                    tuning_grid["n"] = n_obs
                    tuning_grid["selected"] = (
                        np.isclose(
                            tuning_grid["lambda1"],
                            lambda1,
                        )
                        & np.isclose(
                            tuning_grid["lambda2"],
                            lambda2,
                        )
                    )
                    fgl_tuning_frames.append(
                        tuning_grid
                    )

                    for method, q0_hat, q1_hat in (
                        (
                            "proposed_matrix_graph_ConeMALA",
                            q0_proposed,
                            q1_proposed,
                        ),
                        (
                            "DWW14_fused_joint_graphical_lasso",
                            q0_fgl,
                            q1_fgl,
                        ),
                    ):
                        global_rows.append(
                            {
                                "family": family,
                                "effect": effect,
                                "seed": seed,
                                "n": n_obs,
                                "method": method,
                                "q0_rel_fro": relative_fro(
                                    q0_hat,
                                    base["Q_true"],
                                ),
                                "q1_rel_fro": relative_fro(
                                    q1_hat,
                                    candidate["Q_true"],
                                ),
                                "delta_q_rel_fro": relative_fro(
                                    q1_hat - q0_hat,
                                    candidate["Q_true"]
                                    - base["Q_true"],
                                ),
                                "test_nll0": gaussian_nll_precision(
                                    evaluation["X0_test"],
                                    q0_hat,
                                    core,
                                ),
                                "test_nll1": gaussian_nll_precision(
                                    evaluation["X1_test"],
                                    q1_hat,
                                    core,
                                ),
                                "test_nll_mean": 0.5
                                * (
                                    gaussian_nll_precision(
                                        evaluation["X0_test"],
                                        q0_hat,
                                        core,
                                    )
                                    + gaussian_nll_precision(
                                        evaluation["X1_test"],
                                        q1_hat,
                                        core,
                                    )
                                ),
                                "fgl_lambda1_if_applicable": (
                                    lambda1
                                    if method.startswith("DWW14")
                                    else np.nan
                                ),
                                "fgl_lambda2_if_applicable": (
                                    lambda2
                                    if method.startswith("DWW14")
                                    else np.nan
                                ),
                            }
                        )

                    # ---------------------------------------------------------
                    # Differential node-pair localization.
                    # ---------------------------------------------------------
                    proposed_scaffold_scores = (
                        block_change_scores(
                            q0_proposed,
                            q1_proposed,
                            scaffold,
                            core.D,
                        )
                    )

                    fgl_all_scores = (
                        block_change_scores(
                            q0_fgl,
                            q1_fgl,
                            all_pairs,
                            core.D,
                        )
                    )

                    fgl_scaffold_scores = {
                        pair: fgl_all_scores[pair]
                        for pair in scaffold
                    }

                    localization_specs = (
                        (
                            "proposed_matrix_graph_ConeMALA",
                            "known_6_edge_scaffold",
                            proposed_scaffold_scores,
                            scaffold,
                        ),
                        (
                            "DWW14_fused_joint_graphical_lasso",
                            "all_10_node_pairs",
                            fgl_all_scores,
                            all_pairs,
                        ),
                        (
                            "DWW14_fused_joint_graphical_lasso",
                            "postfit_scaffold_restriction",
                            fgl_scaffold_scores,
                            scaffold,
                        ),
                    )

                    for (
                        method,
                        scope,
                        scores,
                        pairs,
                    ) in localization_specs:
                        metrics = rank_metrics(
                            scores,
                            changed_pair,
                            pairs,
                        )

                        localization_rows.append(
                            {
                                "family": family,
                                "effect": effect,
                                "seed": seed,
                                "n": n_obs,
                                "method": method,
                                "scope": scope,
                                "changed_edge": changed_label,
                                "changed_pair": str(
                                    tuple(
                                        sorted(
                                            changed_pair
                                        )
                                    )
                                ),
                                **metrics,
                            }
                        )

                    # ---------------------------------------------------------
                    # Flury84 CPC: changed-edge multivariate contrast.
                    # ---------------------------------------------------------
                    d0_train = edge_contrast(
                        base["Y"],
                        edge_index,
                        core,
                    )
                    d1_train = edge_contrast(
                        candidate["Y"],
                        edge_index,
                        core,
                    )
                    d0_test = edge_contrast(
                        evaluation["X0_test"],
                        edge_index,
                        core,
                    )
                    d1_test = edge_contrast(
                        evaluation["X1_test"],
                        edge_index,
                        core,
                    )

                    (
                        c0_cpc,
                        c1_cpc,
                        _,
                        cpc_optimization,
                    ) = fit_cpc(
                        d0_train,
                        d1_train,
                        core,
                        n_starts=cpc_n_starts,
                        seed=derived_seed(
                            seed,
                            n_obs,
                            edge_index,
                            991,
                        ),
                    )

                    c0_true = (
                        implied_contrast_covariance(
                            base["Q_true"],
                            edge_index,
                            core,
                            edge_ops,
                        )
                    )
                    c1_true = (
                        implied_contrast_covariance(
                            candidate["Q_true"],
                            edge_index,
                            core,
                            edge_ops,
                        )
                    )

                    c0_proposed = (
                        implied_contrast_covariance(
                            q0_proposed,
                            edge_index,
                            core,
                            edge_ops,
                        )
                    )
                    c1_proposed = (
                        implied_contrast_covariance(
                            q1_proposed,
                            edge_index,
                            core,
                            edge_ops,
                        )
                    )

                    true_rotation = (
                        sign_invariant_axis_angle_deg(
                            leading_axis(c0_true),
                            leading_axis(c1_true),
                        )
                    )

                    for (
                        method,
                        c0_hat,
                        c1_hat,
                    ) in (
                        (
                            "proposed_matrix_graph_ConeMALA",
                            c0_proposed,
                            c1_proposed,
                        ),
                        (
                            "Flury84_common_principal_components",
                            c0_cpc,
                            c1_cpc,
                        ),
                    ):
                        estimated_rotation = (
                            sign_invariant_axis_angle_deg(
                                leading_axis(c0_hat),
                                leading_axis(c1_hat),
                            )
                        )

                        cpc_rows.append(
                            {
                                "family": family,
                                "effect": effect,
                                "seed": seed,
                                "n": n_obs,
                                "method": method,
                                "changed_edge": changed_label,
                                "cov0_rel_fro": relative_fro(
                                    c0_hat,
                                    c0_true,
                                ),
                                "cov1_rel_fro": relative_fro(
                                    c1_hat,
                                    c1_true,
                                ),
                                "delta_cov_rel_fro": relative_fro(
                                    c1_hat - c0_hat,
                                    c1_true - c0_true,
                                ),
                                "edge_test_nll_mean": 0.5
                                * (
                                    gaussian_nll_cov(
                                        d0_test,
                                        c0_hat,
                                        core,
                                    )
                                    + gaussian_nll_cov(
                                        d1_test,
                                        c1_hat,
                                        core,
                                    )
                                ),
                                "true_axis_rotation_deg": (
                                    true_rotation
                                ),
                                "estimated_axis_rotation_deg": (
                                    estimated_rotation
                                ),
                                "axis_rotation_abs_error_deg": abs(
                                    estimated_rotation
                                    - true_rotation
                                ),
                                "cpc_optimizer_success_if_applicable": (
                                    bool(
                                        cpc_optimization.success
                                    )
                                    if method.startswith("Flury84")
                                    else np.nan
                                ),
                            }
                        )

                    # ---------------------------------------------------------
                    # PSV15 native-MCMC export.
                    # ---------------------------------------------------------
                    if export_psv15:
                        psv_dir = (
                            output_dir
                            / "PSV15_inputs"
                        )

                        name = (
                            f"{family}_D"
                            f"{safe_float_tag(effect)}_"
                            f"seed{seed}_n{n_obs}"
                        )

                        path = export_psv15_case(
                            psv_dir,
                            name,
                            base,
                            candidate,
                            evaluation,
                            edge_index,
                            core,
                        )

                        psv_manifest_rows.append(
                            {
                                "family": family,
                                "effect": effect,
                                "seed": seed,
                                "n": n_obs,
                                "changed_edge": changed_label,
                                "file": path.resolve().relative_to(repo_root.resolve()).as_posix(),
                            }
                        )

    # =========================================================================
    # Save raw results.
    # =========================================================================
    global_df = pd.DataFrame(global_rows)
    localization_df = pd.DataFrame(
        localization_rows
    )
    cpc_df = pd.DataFrame(cpc_rows)
    fgl_grid_df = pd.concat(
        fgl_tuning_frames,
        ignore_index=True,
    )

    global_df.to_csv(
        output_dir
        / "global_precision_DWW14_vs_proposed.csv",
        index=False,
    )
    localization_df.to_csv(
        output_dir
        / "localization_DWW14_vs_proposed.csv",
        index=False,
    )
    cpc_df.to_csv(
        output_dir
        / "directional_Flury84_vs_proposed.csv",
        index=False,
    )
    fgl_grid_df.to_csv(
        output_dir
        / "DWW14_fgl_validation_grid.csv",
        index=False,
    )

    if export_psv15:
        psv_manifest = pd.DataFrame(
            psv_manifest_rows
        )
        psv_manifest.to_csv(
            output_dir
            / "PSV15_inputs"
            / "manifest.csv",
            index=False,
        )

    # =========================================================================
    # Aggregated summaries.
    # =========================================================================
    summary_fgl = summarize(
        global_df,
        [
            "family",
            "effect",
            "n",
            "method",
        ],
        [
            "q0_rel_fro",
            "q1_rel_fro",
            "delta_q_rel_fro",
            "test_nll_mean",
        ],
    )

    summary_localization = summarize(
        localization_df,
        [
            "family",
            "effect",
            "n",
            "method",
            "scope",
        ],
        [
            "rank_average_ties",
            "auroc",
            "auprc",
        ],
    )

    summary_cpc = summarize(
        cpc_df,
        [
            "family",
            "effect",
            "n",
            "method",
        ],
        [
            "cov0_rel_fro",
            "cov1_rel_fro",
            "delta_cov_rel_fro",
            "edge_test_nll_mean",
            "axis_rotation_abs_error_deg",
        ],
    )

    summary_fgl.to_csv(
        output_dir
        / "SUMMARY_DWW14_vs_proposed.csv",
        index=False,
    )
    summary_localization.to_csv(
        output_dir
        / "SUMMARY_localization.csv",
        index=False,
    )
    summary_cpc.to_csv(
        output_dir
        / "SUMMARY_Flury84_vs_proposed.csv",
        index=False,
    )

    metadata = {
        "build": BUILD_ID,
        "source_experiment_A": (
            "results/experiment_A/"
            "controlled_structural_change_v2/paper"
        ),   
        "scenario_hash": frozen_cfg[
            "scenario_hash"
        ],
        "profile": profile,
        "seeds": list(seeds),
        "n_grid": list(n_grid),
        "effects": list(effects),
        "families": list(families),
        "proposed": {
            "model": (
                "matrix-valued fixed-scaffold graph"
            ),
            "inference": (
                "exact saved product-AIRM "
                "ConeMALA paper posterior"
            ),
            "refit": False,
        },
        "DWW14": {
            "model": (
                "fused joint graphical lasso"
            ),
            "inference": (
                "native R JGL optimization"
            ),
            "truth_used_for_tuning": False,
            "validation_selection": (
                "minimum mean held-out Gaussian "
                "NLL over lambda1/lambda2 grid"
            ),
        },
        "Flury84": {
            "model": (
                "common principal components"
            ),
            "inference": (
                "profiled Gaussian CPC "
                "maximum likelihood"
            ),
            "truth_used_for_fitting": False,
        },
        "PSV15": {
            "model": (
                "Bayesian multiple GGMs"
            ),
            "inference": (
                "authors' native multiGGM MATLAB MCMC"
            ),
            "status": (
                "identical data exported; "
                "native run required"
                if export_psv15
                else "export skipped"
            ),
        },
        "evaluation": {
            "n_validation": n_validation,
            "n_test": n_test,
            "training_data": (
                "exact Experiment A paper observations"
            ),
            "fresh_evaluation_data_only": True,
        },
        "localization_note": (
            "Average tied ranks are used. Proposed "
            "localization is on the known six-edge "
            "scaffold; FGL is also reported on all ten "
            "node pairs and under a post-fit scaffold "
            "restriction."
        ),
    }

    write_json(
        output_dir / "comparison_metadata.json",
        metadata,
    )

    print("\nComparison complete")
    print("-------------------")
    print(f"build: {BUILD_ID}")
    print(f"profile: {profile}")
    print(f"cases: {case_counter}")
    print(f"output: {output_dir.resolve()}")

    return {
        "global": global_df,
        "localization": localization_df,
        "cpc": cpc_df,
        "fgl_grid": fgl_grid_df,
        "summary_fgl": summary_fgl,
        "summary_localization": (
            summary_localization
        ),
        "summary_cpc": summary_cpc,
    }


# =============================================================================
# CLI
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Native-method comparison extending "
            "the frozen Experiment A paper run."
        )
    )
    parser.add_argument(
        "--profile",
        choices=("pilot", "paper"),
        default="pilot",
    )
    parser.add_argument(
        "--repo-root",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--n-validation",
        type=int,
        default=500,
    )
    parser.add_argument(
        "--n-test",
        type=int,
        default=2000,
    )
    parser.add_argument(
        "--skip-psv15-export",
        action="store_true",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.repo_root is None:
        try:
            start = Path(__file__).resolve().parent
        except NameError:
            start = Path.cwd()
        repo_root = find_repo_root(start)
    else:
        repo_root = Path(args.repo_root).resolve()

    output_dir = (
        None
        if args.output_dir is None
        else Path(args.output_dir)
    )

    run_native_competitor_comparison(
        repo_root=repo_root,
        profile=args.profile,
        output_dir=output_dir,
        n_validation=args.n_validation,
        n_test=args.n_test,
        export_psv15=(
            not args.skip_psv15_export
        ),
    )


if __name__ == "__main__":
    main()
