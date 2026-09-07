"""
Experiment E: five-score ablation for leakage-free TCGA patient-level
structural incompatibility.

This script preserves the current five-fold outer-crossfit design:

  ER+ outer-train
      -> ER+ reference-train / clean ER+ calibration split
      -> reference-train-only gene normalization
      -> reference-train-only pairwise r_e=1 CCA maps
      -> ER+ mapped-graph posterior
      -> score-specific reference-train scaling
      -> clean ER+ split-conformal calibration
      -> held-out ER+ / ER- evaluation.

ER- tumors are NEVER used for normalization, CCA-map fitting, graph-posterior
fitting, score scaling, covariance fitting, marginal-edge weighting, or
conformal calibration.

Exactly five score channels are compared:

1. raw_projected_magnitude
       sum_e [ s_{e,i}(z)^2 + s_{e,j}(z)^2 ]
   where s_{e,i}=a_{e,i}^T z_i and s_{e,j}=a_{e,j}^T z_j.
   This asks whether unusually large CCA-projected coordinates alone explain
   the result.

2. unweighted_cca_contrasts
       sum_e delta_e(z)^2,
       delta_e(z)=a_{e,i}^T z_i-a_{e,j}^T z_j.
   This uses the same frozen CCA maps and graph edge set but no learned weights.

3. independent_edge_precision
       rho ||z||^2 + sum_e tau_e delta_e(z)^2,
       tau_e = 1 / Var_train[delta_e].
   Each edge receives its own marginal precision estimated independently from
   ER+ reference-training data; there is no common graph-precision likelihood.
   This is the key ablation for whether joint graph coupling adds information.

4. empirical_covariance
       z^T Sigma_train^{-1} z,
   where Sigma_train is the ordinary empirical covariance of the 15 normalized
   genes in the ER+ reference-training set.

5. proposed_mapped_graph
       z^T Qbar_A z,
       Qbar_A = rho I + sum_e wbar_e b_e b_e^T,
   with wbar_e obtained from the same scalar mapped-edge posterior used in the
   current patient-level experiment.

Every score is robustly centered/scaled using ER+ reference-training scores
only, then conformalized using the same clean ER+ calibration set.  Ranking
metrics are invariant to that positive affine scaling, but keeping the same
pipeline makes the binary comparisons directly comparable.

Outputs include:
  outer_oof_predictions.csv
  outer_method_metrics.csv
  outer_method_pairwise_vs_graph.csv
  outer_fold_method_metrics.csv
  outer_conformal_alpha_sensitivity.csv
  score_method_definitions.csv
  outer_summary.json
and fold-level audits/posterior outputs.

Place at, for example:
  experiments/tcga/run_experiment_E_five_score_ablation.py

Run from repository root:
  python3 -u experiments/tcga/run_experiment_E_five_score_ablation.py --profile smoke
  python3 -u experiments/tcga/run_experiment_E_five_score_ablation.py --profile pilot
  caffeinate -i python3 -u experiments/tcga/run_experiment_E_five_score_ablation.py --profile paper
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import ssl
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

Array = np.ndarray
Edge = Tuple[int, int]

BUILD = "E_FIVE_SCORE_ABLATION_V1_20260905"
ER_FIELD = "ER_Status_nature2012"
CLIN_URL = (
    "https://tcga.xenahubs.net/download/"
    "TCGA.BRCA.sampleMap/BRCA_clinicalMatrix.gz"
)
ALPHA_GRID = (0.025, 0.05, 0.075, 0.10, 0.15, 0.20)

METHODS = (
    "raw_projected_magnitude",
    "unweighted_cca_contrasts",
    "independent_edge_precision",
    "empirical_covariance",
    "proposed_mapped_graph",
)
GRAPH_METHOD = "proposed_mapped_graph"


# =============================================================================
# Repository imports
# =============================================================================

def find_repo_root(start: Path) -> Path:
    for p in (start.resolve(), *start.resolve().parents):
        if (p / "src" / "gene_module_conemala_core.py").exists():
            return p
    raise FileNotFoundError(
        "Repository root not found. Expected src/gene_module_conemala_core.py."
    )


try:
    START = Path(__file__).resolve().parent
except NameError:
    START = Path.cwd()

REPO_ROOT = find_repo_root(START)
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import gene_module_conemala_core as core
import tcga_brca_data as data
import scalar_edge_maps as sem
import scaffold_orbits as scaff


# =============================================================================
# Small utilities
# =============================================================================

def sym(a: Array) -> Array:
    a = np.asarray(a, float)
    return 0.5 * (a + a.T)


def json_safe(x):
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return json_safe(x.item())
    if isinstance(x, Path):
        return str(x)
    if x is pd.NA:
        return None
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def write_json(path: Path, obj: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(dict(obj)), f, indent=2, sort_keys=True)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse_grid(text: str) -> Tuple[float, ...]:
    vals = tuple(float(x.strip()) for x in text.split(",") if x.strip())
    if not vals or any(not 0 < x < 1 for x in vals):
        raise argparse.ArgumentTypeError("alpha-grid values must lie in (0,1)")
    return vals


def module_name(i: int) -> str:
    names = [
        "Immune",
        "Metabolic",
        "Structural/EMT",
        "Signalling",
        "Epigenetic",
    ]
    return names[int(i)]


def edge_name(e: Edge) -> str:
    return f"{module_name(e[0])}--{module_name(e[1])}"


# =============================================================================
# Clinical ER labels -- unchanged from the current five-fold pipeline
# =============================================================================

def ensure_clinical_file(path: Optional[str], verify_ssl: bool) -> Path:
    if path:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(p)
        return p

    cache = REPO_ROOT / "data" / "cache"
    candidates = [
        cache / "BRCA_clinicalMatrix.gz",
        cache / "TCGA_BRCA_clinicalMatrix.gz",
        cache / "TCGA.BRCA.BRCA_clinicalMatrix",
    ]
    for p in candidates:
        if p.exists():
            return p

    p = cache / "BRCA_clinicalMatrix.gz"
    p.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {CLIN_URL} -> {p}")
    if verify_ssl:
        urllib.request.urlretrieve(CLIN_URL, p)
    else:
        ctx = ssl._create_unverified_context()
        with urllib.request.urlopen(CLIN_URL, context=ctx) as r, p.open("wb") as f:
            shutil.copyfileobj(r, f)
    return p


def read_clinical(path: Path, er_field: str) -> pd.DataFrame:
    compression = "gzip" if path.suffix == ".gz" else "infer"
    df = pd.read_csv(path, sep="\t", compression=compression, low_memory=False)
    if er_field in df.columns:
        return df

    dfi = pd.read_csv(
        path,
        sep="\t",
        compression=compression,
        index_col=0,
        low_memory=False,
    )
    if er_field in dfi.index.astype(str):
        out = dfi.T.copy()
        out.index.name = "sample"
        return out.reset_index()

    near = [
        str(c)
        for c in df.columns
        if "ER" in str(c).upper() or "ESTROGEN" in str(c).upper()
    ]
    raise KeyError(f"{er_field!r} not found; ER-like columns: {near[:30]}")


def patient_id(sample: str) -> str:
    s = str(sample).strip()
    p = s.split("-")
    return "-".join(p[:3]) if len(p) >= 3 and p[0].upper() == "TCGA" else s


def parse_er(v) -> Optional[str]:
    if v is None or pd.isna(v):
        return None
    s = str(v).strip().lower()
    if not s or s in {
        "nan",
        "na",
        "n/a",
        "unknown",
        "not available",
        "[not available]",
    }:
        return None
    if s in {"negative", "neg", "er negative", "er-negative", "0"} or (
        "negative" in s and "positive" not in s
    ):
        return "ER-negative"
    if s in {"positive", "pos", "er positive", "er-positive", "1"} or (
        "positive" in s and "negative" not in s
    ):
        return "ER-positive"
    return None


def assign_er(panel, clin: pd.DataFrame, er_field: str) -> pd.DataFrame:
    preferred = [
        "sample",
        "sampleID",
        "sample_id",
        "_sample",
        "Sample",
        "patient",
        "patient_id",
    ]
    idcol = next((c for c in preferred if c in clin.columns and c != er_field), None)
    if idcol is None:
        idcol = next(c for c in clin.columns if c != er_field)

    c = clin[[idcol, er_field]].copy()
    c[idcol] = c[idcol].astype(str).str.strip()
    c["patient_id"] = c[idcol].map(patient_id)
    c["er_context"] = c[er_field].map(parse_er)

    usable = c[c.er_context.notna()].copy()
    sample_lookup = {
        str(s): str(l) for s, l in zip(usable[idcol], usable.er_context)
    }
    patient_lookup = {}
    for pid, g in usable.groupby("patient_id"):
        vals = sorted(set(g.er_context.astype(str)))
        if len(vals) == 1:
            patient_lookup[str(pid)] = vals[0]

    rows = []
    for i, sid0 in enumerate(panel.sample_ids):
        sid = str(sid0)
        pid = (
            str(panel.patient_ids[i])
            if hasattr(panel, "patient_ids")
            else patient_id(sid)
        )
        lab = sample_lookup.get(sid)
        src = "sample"
        if lab is None:
            lab = patient_lookup.get(pid)
            src = "patient" if lab is not None else "missing"
        rows.append(
            dict(
                cohort_index=i,
                sample_id=sid,
                patient_id=pid,
                er_context=lab,
                er_match_source=src,
            )
        )

    out = pd.DataFrame(rows)
    npos = int(np.sum(out.er_context == "ER-positive"))
    nneg = int(np.sum(out.er_context == "ER-negative"))
    nmiss = int(out.er_context.isna().sum())
    print(f"ER audit: ER+={npos}, ER-={nneg}, missing={nmiss}")
    if (npos, nneg) != (601, 179):
        raise RuntimeError(
            f"Unexpected validated ER counts: ER+={npos}, ER-={nneg}; "
            "expected 601/179."
        )
    return out


# =============================================================================
# Fold construction and training-only normalization
# =============================================================================

def outer_folds(
    assignments: pd.DataFrame,
    k: int,
    seed: int,
) -> List[Dict[str, Array]]:
    er = assignments.er_context.to_numpy(object)
    pos = np.flatnonzero(er == "ER-positive")
    neg = np.flatnonzero(er == "ER-negative")
    rng = np.random.default_rng(seed)
    pp = [np.sort(x.astype(int)) for x in np.array_split(rng.permutation(pos), k)]
    nn = [np.sort(x.astype(int)) for x in np.array_split(rng.permutation(neg), k)]
    return [dict(test_id=pp[i], test_ood=nn[i]) for i in range(k)]


def inner_split(
    remaining_pos: Array,
    fraction: float,
    seed: int,
) -> Tuple[Array, Array]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(np.asarray(remaining_pos, int))
    ncal = min(max(int(round(fraction * len(perm))), 20), len(perm) - 60)
    return np.sort(perm[ncal:]), np.sort(perm[:ncal])


def normalize_from_train(
    raw: Array,
    train: Array,
) -> Tuple[Array, Array, Array]:
    x = np.asarray(raw, float)
    idx = np.asarray(train, int)
    mu = x[idx].mean(0)
    sd = x[idx].std(0, ddof=1)
    if np.any(sd <= 1e-12) or np.any(~np.isfinite(sd)):
        raise RuntimeError("Invalid training SD")
    z = (x - mu) / sd
    if np.max(np.abs(z[idx].mean(0))) > 1e-10:
        raise RuntimeError("Training-centering audit failed")
    return z, mu, sd


# =============================================================================
# Exact scalar-AIRM posterior and MH-corrected MALA in theta=log w
# Unchanged from current Experiment E implementation.
# =============================================================================

@dataclass(frozen=True)
class MCMCConfig:
    chains: int
    burn: int
    retained: int
    thin: int
    pilot: int
    h0: float
    low: float
    high: float
    rhat_max: float
    ess_min: float


def mcmc_config(profile: str) -> MCMCConfig:
    if profile == "smoke":
        return MCMCConfig(2, 100, 160, 1, 100, 0.02, 0.35, 0.90, 2.0, 5.0)
    if profile == "pilot":
        return MCMCConfig(4, 1000, 2500, 2, 300, 0.02, 0.45, 0.80, 1.05, 400.0)
    if profile == "paper":
        return MCMCConfig(4, 4000, 8000, 10, 500, 0.02, 0.45, 0.80, 1.05, 400.0)
    raise ValueError(profile)


class ScalarPosterior:
    """Q(w)=rho I + sum_e w_e b_e b_e^T; w_e~Wishart_1(nu,psi)."""

    def __init__(
        self,
        y: Array,
        lifts: Sequence[Array],
        rho: float = 0.5,
        nu: float = 3.0,
        psi: float = 1 / 3,
    ):
        self.y = np.asarray(y, float)
        self.n, self.p = self.y.shape
        self.rho = float(rho)
        self.nu = float(nu)
        self.psi = float(psi)
        self.power = 0.5 * (self.nu - 2.0)
        self.scatter = sym(self.y.T @ self.y)

        bs = []
        for B in lifts:
            B = np.asarray(B, float)
            if B.shape == (self.p, 1):
                b = B[:, 0]
            elif B.shape == (self.p,):
                b = B
            elif B.shape == (1, self.p):
                b = B[0]
            else:
                raise ValueError(f"Unexpected scalar lift shape {B.shape}")
            bs.append(b)
        self.b = np.stack(bs)
        self.E = len(bs)
        self.bSb = np.einsum("ep,pq,eq->e", self.b, self.scatter, self.b)

    def Q(self, w: Array) -> Array:
        q = self.rho * np.eye(self.p)
        for e in range(self.E):
            q += float(w[e]) * np.outer(self.b[e], self.b[e])
        return sym(q)

    def target_grad(self, theta: Array) -> Tuple[float, Array]:
        theta = np.asarray(theta, float)
        if (
            np.any(~np.isfinite(theta))
            or theta.max() > 50
            or theta.min() < -50
        ):
            return -np.inf, np.full_like(theta, np.nan)

        w = np.exp(theta)
        q = self.Q(w)
        sign, ld = np.linalg.slogdet(q)
        if sign <= 0 or not np.isfinite(ld):
            return -np.inf, np.full_like(theta, np.nan)

        try:
            sol = np.linalg.solve(q, self.b.T)
        except np.linalg.LinAlgError:
            return -np.inf, np.full_like(theta, np.nan)

        bQb = np.sum(self.b.T * sol, axis=0)
        loglik = 0.5 * self.n * ld - 0.5 * np.trace(self.scatter @ q)
        dlik = 0.5 * self.n * bQb - 0.5 * self.bSb

        logprior = np.sum(self.power * theta - 0.5 * w / self.psi)
        dprior = self.power / w - 0.5 / self.psi

        # +sum(theta) converts Lebesgue dw density to dtheta density.
        logp = float(loglik + logprior + theta.sum())
        grad = w * (dlik + dprior) + 1.0
        if not np.isfinite(logp) or np.any(~np.isfinite(grad)):
            return -np.inf, np.full_like(theta, np.nan)
        return logp, grad


def logq(x: Array, mu: Array, h: float) -> float:
    d = x.size
    z = (x - mu) / h
    return float(
        -0.5 * z @ z - d * math.log(h) - 0.5 * d * math.log(2 * math.pi)
    )


def transition(
    post: ScalarPosterior,
    theta: Array,
    lp: float,
    g: Array,
    h: float,
    rng,
) -> Tuple[Array, float, Array, bool, bool]:
    mf = theta + 0.5 * h * h * g
    prop = mf + h * rng.standard_normal(theta.size)
    lpp, gp = post.target_grad(prop)
    if not np.isfinite(lpp) or np.any(~np.isfinite(gp)):
        return theta, lp, g, False, True
    mr = prop + 0.5 * h * h * gp
    la = lpp - lp + logq(theta, mr, h) - logq(prop, mf, h)
    if math.log(rng.uniform()) < min(0.0, la):
        return prop, lpp, gp, True, False
    return theta, lp, g, False, False


def pilot_accept(
    post: ScalarPosterior,
    h: float,
    n: int,
    seed: int,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    th = 0.02 * rng.standard_normal(post.E)
    lp, g = post.target_grad(th)
    acc = fail = 0
    for _ in range(n):
        th, lp, g, ok, bad = transition(post, th, lp, g, h, rng)
        acc += int(ok)
        fail += int(bad)
    return acc / max(n, 1), fail / max(n, 1)


def tune_h(
    post: ScalarPosterior,
    cfg: MCMCConfig,
    seed: int,
) -> Tuple[float, pd.DataFrame]:
    hs = np.unique(cfg.h0 * (2.0 ** np.arange(-5, 6, dtype=float)))
    rows = []
    best = None
    mid = 0.5 * (cfg.low + cfg.high)
    for k, h in enumerate(hs):
        acc, fail = pilot_accept(post, float(h), cfg.pilot, seed + k)
        score = (
            100 + fail
            if fail > 0.05
            else (
                abs(acc - mid)
                if cfg.low <= acc <= cfg.high
                else 10 + abs(acc - mid)
            )
        )
        rows.append(
            dict(
                candidate_h=float(h),
                pilot_acceptance=acc,
                pilot_failure_rate=fail,
            )
        )
        if best is None or score < best[0]:
            best = (score, float(h))
    tab = pd.DataFrame(rows)
    tab["selected"] = np.isclose(tab.candidate_h, best[1])
    return best[1], tab


def run_chain(
    post: ScalarPosterior,
    cfg: MCMCConfig,
    h: float,
    seed: int,
    chain_index: int,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    th = (
        0.05 * (chain_index - 0.5 * (cfg.chains - 1)) * np.ones(post.E)
        + 0.02 * rng.standard_normal(post.E)
    )
    lp, g = post.target_grad(th)
    burn_acc = prod_acc = fail = 0

    for _ in range(cfg.burn):
        th, lp, g, ok, bad = transition(post, th, lp, g, h, rng)
        burn_acc += int(ok)
        fail += int(bad)

    draws = np.empty((cfg.retained, post.E))
    keep = 0
    nt = cfg.retained * cfg.thin
    for t in range(nt):
        th, lp, g, ok, bad = transition(post, th, lp, g, h, rng)
        prod_acc += int(ok)
        fail += int(bad)
        if (t + 1) % cfg.thin == 0:
            draws[keep] = th
            keep += 1

    return dict(
        theta=draws,
        burn_acc=burn_acc / max(cfg.burn, 1),
        prod_acc=prod_acc / max(nt, 1),
        fail=fail / max(cfg.burn + nt, 1),
    )


def split_rhat(x: Array) -> Array:
    x = np.asarray(x, float)
    C, N, P = x.shape
    h = N // 2
    z = np.concatenate([x[:, :h], x[:, h : 2 * h]], axis=0)
    m, n, _ = z.shape
    chain_mean = z.mean(1)
    chain_var = z.var(1, ddof=1)
    W = chain_var.mean(0)
    B = n * chain_mean.var(0, ddof=1)
    vhat = (n - 1) / n * W + B / n
    out = np.ones(P)
    mask = W > 0
    out[mask] = np.sqrt(vhat[mask] / W[mask])
    return out


def acf_fft(x: Array) -> Array:
    x = np.asarray(x, float)
    x = x - x.mean()
    n = len(x)
    den = x @ x
    if n < 2 or den <= 0:
        return np.ones(n)
    size = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(x, n=size)
    ac = np.fft.irfft(f * np.conjugate(f), n=size)[:n] / np.arange(n, 0, -1)
    return ac / ac[0]


def ess_one(ch: Array) -> float:
    ch = np.asarray(ch, float)
    m, n = ch.shape
    rho = np.mean([acf_fft(ch[j]) for j in range(m)], axis=0)
    tau = 1.0
    t = 1
    while t + 1 < n:
        pair = rho[t] + rho[t + 1]
        if not np.isfinite(pair) or pair <= 0:
            break
        tau += 2 * pair
        t += 2
    return float(min(m * n, m * n / max(tau, 1.0)))


def diagnostics(
    theta: Array,
    results: Sequence[Mapping[str, object]],
    edges: Sequence[Edge],
    cfg: MCMCConfig,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    rh = split_rhat(theta)
    es = np.array([ess_one(theta[:, :, j]) for j in range(theta.shape[2])])
    tab = pd.DataFrame(
        dict(
            edge=[edge_name(e) for e in edges],
            split_rhat=rh,
            ess=es,
        )
    )
    summary = dict(
        max_split_rhat=float(rh.max()),
        min_ess=float(es.min()),
        mean_burn_acceptance=float(np.mean([r["burn_acc"] for r in results])),
        mean_production_acceptance=float(
            np.mean([r["prod_acc"] for r in results])
        ),
        max_numerical_failure_rate=float(np.max([r["fail"] for r in results])),
    )
    summary["passed"] = bool(
        summary["max_split_rhat"] <= cfg.rhat_max
        and summary["min_ess"] >= cfg.ess_min
        and summary["max_numerical_failure_rate"] == 0.0
    )
    return tab, summary


# =============================================================================
# Five score channels
# =============================================================================

def lift_matrix(lifts: Sequence[Array], p: int) -> Array:
    """Return E x p matrix whose e-th row is b_e^T."""
    rows = []
    for B in lifts:
        B = np.asarray(B, float)
        if B.shape == (p, 1):
            b = B[:, 0]
        elif B.shape == (p,):
            b = B
        elif B.shape == (1, p):
            b = B[0]
        else:
            raise ValueError(f"Unexpected scalar lift shape {B.shape}")
        rows.append(b)
    return np.stack(rows)


def cca_contrast_and_projection_features(
    z: Array,
    bmat: Array,
    edges: Sequence[Edge],
) -> Tuple[Array, Array]:
    """
    Returns
    -------
    delta : (n,E)
        Frozen CCA edge contrasts b_e^T z.
    projected_magnitude : (n,)
        Sum across edges of the squared two endpoint projected scores.

    For the scalar mapped edge b_e contains +a_{e,i} in node i's block and
    -a_{e,j} in node j's block.  We recover the two endpoint projections from
    those blocks, so no additional assumptions about the scalar_edge_maps
    object interface are needed.
    """
    z = np.asarray(z, float)
    n, p = z.shape
    M = int(core.M)
    if p % M != 0:
        raise RuntimeError(f"p={p} is not divisible by number of modules M={M}")
    d = p // M
    if d != 3:
        raise RuntimeError(f"Expected 3 genes/module in TCGA testbed, got d={d}")

    delta = z @ bmat.T
    projected = np.zeros(n, float)

    for k, (i, j) in enumerate(edges):
        b = bmat[k]
        sli = slice(i * d, (i + 1) * d)
        slj = slice(j * d, (j + 1) * d)

        ai = b[sli]
        aj = -b[slj]

        # Audit that the scalar lift has support only on the two endpoints.
        mask = np.ones(p, bool)
        mask[sli] = False
        mask[slj] = False
        if np.linalg.norm(b[mask]) > 1e-10:
            raise RuntimeError(
                f"Edge lift {edge_name((i,j))} has unexpected off-endpoint support"
            )

        si = z[:, sli] @ ai
        sj = z[:, slj] @ aj
        projected += si * si + sj * sj

        # Orientation audit: b^T z must equal si-sj.
        if not np.allclose(delta[:, k], si - sj, atol=1e-9, rtol=1e-8):
            raise RuntimeError(
                f"CCA contrast audit failed for edge {edge_name((i,j))}"
            )

    return delta, projected


def independent_edge_precisions(
    delta_train: Array,
    variance_floor: float = 1e-10,
) -> Tuple[Array, Array]:
    """Marginal precision tau_e = 1 / sample Var_train(delta_e)."""
    delta_train = np.asarray(delta_train, float)
    var = delta_train.var(axis=0, ddof=1)
    if np.any(~np.isfinite(var)):
        raise RuntimeError("Non-finite independent-edge variance")
    if np.any(var <= variance_floor):
        bad = np.flatnonzero(var <= variance_floor)
        raise RuntimeError(
            f"Near-zero independent-edge variance for edges {bad.tolist()}; "
            "do not silently regularize the marginal baseline."
        )
    return 1.0 / var, var


def empirical_precision(
    z_train: Array,
    eig_tol: float = 1e-10,
) -> Tuple[Array, Dict[str, float]]:
    """
    Ordinary sample-covariance precision baseline.

    No shrinkage is used.  Because p=15 and n_train≈384-385, the empirical
    covariance should be positive definite.  If it is not numerically positive
    definite, this function fails rather than silently converting the requested
    empirical-covariance baseline into a regularized method.
    """
    z_train = np.asarray(z_train, float)
    cov = np.cov(z_train, rowvar=False, ddof=1)
    cov = sym(cov)
    ev = np.linalg.eigvalsh(cov)
    if not np.all(np.isfinite(ev)) or ev.min() <= eig_tol:
        raise RuntimeError(
            "Empirical training covariance is not safely positive definite: "
            f"min eigenvalue={float(ev.min()):.6g}. "
            "Use a separately declared shrinkage baseline later rather than "
            "silently changing this ablation."
        )
    prec = sym(np.linalg.inv(cov))
    audit = dict(
        covariance_min_eigenvalue=float(ev.min()),
        covariance_max_eigenvalue=float(ev.max()),
        covariance_condition_number=float(ev.max() / ev.min()),
        precision_min_eigenvalue=float(np.linalg.eigvalsh(prec).min()),
    )
    return prec, audit


def qscore(z: Array, q: Array) -> Array:
    z = np.asarray(z, float)
    q = np.asarray(q, float)
    return np.einsum("ni,ij,nj->n", z, q, z)


def build_five_scores(
    z: Array,
    train: Array,
    edges: Sequence[Edge],
    lifts: Sequence[Array],
    rho: float,
    qbar_graph: Array,
) -> Tuple[Dict[str, Array], pd.DataFrame, Dict[str, float]]:
    """Construct all five RAW score channels using training quantities only."""
    z = np.asarray(z, float)
    train = np.asarray(train, int)
    p = z.shape[1]
    bmat = lift_matrix(lifts, p)
    delta, raw_projected = cca_contrast_and_projection_features(z, bmat, edges)

    unweighted = np.sum(delta * delta, axis=1)

    tau, var = independent_edge_precisions(delta[train])
    independent = rho * np.sum(z * z, axis=1) + (delta * delta) @ tau

    emp_prec, emp_audit = empirical_precision(z[train])
    empirical = qscore(z, emp_prec)

    graph = qscore(z, qbar_graph)

    scores = {
        "raw_projected_magnitude": raw_projected,
        "unweighted_cca_contrasts": unweighted,
        "independent_edge_precision": independent,
        "empirical_covariance": empirical,
        "proposed_mapped_graph": graph,
    }

    if tuple(scores) != METHODS:
        raise RuntimeError("Five-score method ordering changed unexpectedly")
    for name, s in scores.items():
        if s.shape != (len(z),) or np.any(~np.isfinite(s)):
            raise RuntimeError(f"Invalid score array for {name}")

    edge_audit = pd.DataFrame(
        {
            "edge": [edge_name(e) for e in edges],
            "independent_edge_train_variance": var,
            "independent_edge_precision": tau,
        }
    )
    return scores, edge_audit, emp_audit


# =============================================================================
# Score scaling, conformal p-values, and metrics
# =============================================================================

def robust_fit(s: Array) -> Tuple[float, float]:
    s = np.asarray(s, float)
    center = float(np.median(s))
    mad = float(np.median(np.abs(s - center)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = float(np.std(s, ddof=1))
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = 1.0
    return center, scale


def conformal_p(cal: Array, qry: Array) -> Array:
    cal = np.asarray(cal, float)
    qry = np.asarray(qry, float)
    return (1.0 + np.sum(cal[:, None] >= qry[None, :], axis=0)) / (len(cal) + 1.0)


def auc(y: Array, s: Array) -> float:
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    pos = s[y == 1]
    neg = s[y == 0]
    d = pos[:, None] - neg[None, :]
    return float(np.mean(d > 0) + 0.5 * np.mean(d == 0))


def ap(y: Array, s: Array) -> float:
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    npos = int(np.sum(y == 1))
    if npos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys == 1)
    fp = np.cumsum(ys == 0)
    precision = tp / np.maximum(tp + fp, 1)
    return float(np.sum(precision[ys == 1]) / npos)


def classify(y: Array, pval: Array, alpha: float) -> Dict[str, object]:
    y = np.asarray(y, int)
    pred = (np.asarray(pval, float) <= alpha).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        tpr=tp / (tp + fn),
        fpr=fp / (fp + tn),
        precision=tp / (tp + fp) if tp + fp else float("nan"),
        specificity=tn / (tn + fp),
    )


def wilson(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    ph = k / n
    z2 = z * z
    den = 1 + z2 / n
    center = (ph + z2 / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z2 / (4 * n * n)) / den
    return max(0.0, center - half), min(1.0, center + half)


def paired_stratified_bootstrap(
    y: Array,
    scores: Mapping[str, Array],
    B: int,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    One common stratified resample is used for every method in every replicate.
    This yields method CIs and paired graph-minus-baseline CIs.
    """
    y = np.asarray(y, int)
    score_arr = {k: np.asarray(v, float) for k, v in scores.items()}
    i0 = np.flatnonzero(y == 0)
    i1 = np.flatnonzero(y == 1)
    rng = np.random.default_rng(seed)

    auc_boot = {m: np.empty(B, float) for m in METHODS}
    ap_boot = {m: np.empty(B, float) for m in METHODS}

    for b in range(B):
        idx = np.r_[
            rng.choice(i0, len(i0), replace=True),
            rng.choice(i1, len(i1), replace=True),
        ]
        yb = y[idx]
        for m in METHODS:
            sb = score_arr[m][idx]
            auc_boot[m][b] = auc(yb, sb)
            ap_boot[m][b] = ap(yb, sb)

    method_rows = []
    for m in METHODS:
        method_rows.append(
            dict(
                method=m,
                auroc=float(auc(y, score_arr[m])),
                auroc_ci95_low=float(np.quantile(auc_boot[m], 0.025)),
                auroc_ci95_high=float(np.quantile(auc_boot[m], 0.975)),
                auprc=float(ap(y, score_arr[m])),
                auprc_ci95_low=float(np.quantile(ap_boot[m], 0.025)),
                auprc_ci95_high=float(np.quantile(ap_boot[m], 0.975)),
            )
        )

    diff_rows = []
    g_auc = auc_boot[GRAPH_METHOD]
    g_ap = ap_boot[GRAPH_METHOD]
    g_auc_point = auc(y, score_arr[GRAPH_METHOD])
    g_ap_point = ap(y, score_arr[GRAPH_METHOD])
    for m in METHODS:
        if m == GRAPH_METHOD:
            continue
        da = g_auc - auc_boot[m]
        dp = g_ap - ap_boot[m]
        diff_rows.append(
            dict(
                baseline=m,
                delta_auroc_graph_minus_baseline=float(
                    g_auc_point - auc(y, score_arr[m])
                ),
                delta_auroc_ci95_low=float(np.quantile(da, 0.025)),
                delta_auroc_ci95_high=float(np.quantile(da, 0.975)),
                delta_auprc_graph_minus_baseline=float(
                    g_ap_point - ap(y, score_arr[m])
                ),
                delta_auprc_ci95_low=float(np.quantile(dp, 0.025)),
                delta_auprc_ci95_high=float(np.quantile(dp, 0.975)),
            )
        )

    return pd.DataFrame(method_rows), pd.DataFrame(diff_rows)


# =============================================================================
# One outer fold
# =============================================================================

def run_fold(
    fidx: int,
    spec: Mapping[str, Array],
    all_pos: Array,
    panel,
    assign: pd.DataFrame,
    edges: Sequence[Edge],
    args,
    out: Path,
) -> Tuple[pd.DataFrame, Dict[str, object], pd.DataFrame]:
    fno = fidx + 1
    fd = out / f"fold_{fno:02d}"
    fd.mkdir(parents=True, exist_ok=True)

    pred_path = fd / "fold_test_predictions.csv"
    sum_path = fd / "fold_summary.json"
    metric_path = fd / "fold_method_metrics.csv"

    if pred_path.exists() and sum_path.exists() and metric_path.exists() and not args.force:
        with sum_path.open() as f:
            sm = json.load(f)
        if sm.get("build") != BUILD:
            raise RuntimeError(
                f"Fold {fno} belongs to another build; use --force or a new output directory"
            )
        print(f"[resume] fold {fno}")
        return pd.read_csv(pred_path), sm, pd.read_csv(metric_path)

    test_id = np.asarray(spec["test_id"], int)
    test_ood = np.asarray(spec["test_ood"], int)
    remaining = np.setdiff1d(all_pos, test_id)
    train, cal = inner_split(
        remaining,
        args.calibration_fraction,
        args.seed + 10000 + fidx,
    )

    sets = {"train": train, "cal": cal, "test_id": test_id, "test_ood": test_ood}
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if np.intersect1d(sets[a], sets[b]).size:
                raise RuntimeError(f"Fold {fno} leakage between {a} and {b}")

    print("\n" + "=" * 78)
    print(
        f"OUTER FOLD {fno}/{args.n_folds}: "
        f"train ER+={len(train)}, cal ER+={len(cal)}, "
        f"test ER+={len(test_id)}, test ER-={len(test_ood)}"
    )

    # ------------------------------------------------------------------
    # Training-only normalization and CCA maps.
    # ------------------------------------------------------------------
    z, mu, sd = normalize_from_train(panel.raw_expression, train)
    pd.DataFrame(
        {
            "gene": core.GENES,
            "reference_train_mean": mu,
            "reference_train_sd": sd,
        }
    ).to_csv(fd / "training_only_normalization.csv", index=False)

    maps = sem.fit_all_maps(z[train], edges, ridge=args.cca_ridge)
    sem.save_maps(fd / "scalar_edge_maps.npz", maps)
    audit = sem.audit_table(maps)
    audit.to_csv(fd / "scalar_edge_map_audit.csv", index=False)
    sem.loading_table(maps).to_csv(fd / "scalar_edge_map_loadings.csv", index=False)
    lifts = sem.build_edge_lifts(maps, edges, p=z.shape[1])

    # ------------------------------------------------------------------
    # Proposed mapped graph posterior -- unchanged current pipeline.
    # ------------------------------------------------------------------
    post = ScalarPosterior(
        z[train],
        lifts,
        rho=args.rho,
        nu=args.nu,
        psi=args.psi,
    )
    cfg = mcmc_config(args.profile)
    h, tune = tune_h(post, cfg, args.seed + 100000 + 1000 * fidx)
    tune.to_csv(fd / "sampler_tuning.csv", index=False)
    print(
        f"selected h={h:.6g}, "
        f"pilot acc={float(tune.loc[tune.selected, 'pilot_acceptance'].iloc[0]):.3f}"
    )

    res = []
    t0 = time.perf_counter()
    for c in range(cfg.chains):
        r = run_chain(
            post,
            cfg,
            h,
            args.seed + 200000 + 10000 * fidx + c,
            c,
        )
        res.append(r)
        print(
            f" chain {c+1}: burn={r['burn_acc']:.3f}, "
            f"prod={r['prod_acc']:.3f}, fail={r['fail']:.4f}"
        )
    runtime = time.perf_counter() - t0

    theta = np.stack([r["theta"] for r in res])
    dtab, dsm = diagnostics(theta, res, edges, cfg)
    dtab.to_csv(fd / "sampler_diagnostics.csv", index=False)
    if args.profile != "smoke" and not dsm["passed"]:
        raise RuntimeError(f"Fold {fno} diagnostic gate failed: {dsm}")

    meanw = np.exp(theta).mean(axis=(0, 1))
    qbar = post.Q(meanw)
    qbar_min_eig = float(np.linalg.eigvalsh(qbar).min())

    pd.DataFrame(
        {
            "edge": [edge_name(e) for e in edges],
            "posterior_mean_weight": meanw,
            "posterior_mean_log_weight": theta.mean(axis=(0, 1)),
        }
    ).to_csv(fd / "posterior_mean_weights.csv", index=False)
    np.savez_compressed(
        fd / "reference_geometry.npz",
        posterior_mean_weights=meanw,
        posterior_mean_precision=qbar,
    )

    # ------------------------------------------------------------------
    # Construct exactly five raw score channels.
    # ------------------------------------------------------------------
    raw_scores, edge_baseline_audit, emp_cov_audit = build_five_scores(
        z=z,
        train=train,
        edges=edges,
        lifts=lifts,
        rho=args.rho,
        qbar_graph=qbar,
    )
    edge_baseline_audit.to_csv(fd / "independent_edge_precision_audit.csv", index=False)
    write_json(fd / "empirical_covariance_audit.json", emp_cov_audit)

    # Score-specific training-only scaling and common clean calibration.
    score_scaling = {}
    scaled_scores: Dict[str, Array] = {}
    pvalues_all: Dict[str, Array] = {}
    for method in METHODS:
        center, scale = robust_fit(raw_scores[method][train])
        scaled = (raw_scores[method] - center) / scale
        scaled_scores[method] = scaled
        score_scaling[method] = dict(center=center, scale=scale)
        pvalues_all[method] = conformal_p(scaled[cal], scaled)

    write_json(
        fd / "score_scaling.json",
        {
            "fit_on": "ER-positive reference-training only",
            "methods": score_scaling,
        },
    )

    cal_df = pd.DataFrame(
        {
            "cohort_index": cal,
            "sample_id": [str(panel.sample_ids[i]) for i in cal],
        }
    )
    for method in METHODS:
        cal_df[f"raw_{method}"] = raw_scores[method][cal]
        cal_df[f"scaled_{method}"] = scaled_scores[method][cal]
    cal_df.to_csv(fd / "calibration_scores.csv", index=False)

    # ------------------------------------------------------------------
    # Held-out scoring.
    # ------------------------------------------------------------------
    idx = np.r_[test_id, test_ood]
    y = np.r_[
        np.zeros(len(test_id), int),
        np.ones(len(test_ood), int),
    ]

    pred = pd.DataFrame(
        {
            "fold": fno,
            "cohort_index": idx,
            "sample_id": [str(panel.sample_ids[i]) for i in idx],
            "patient_id": [
                str(panel.patient_ids[i])
                if hasattr(panel, "patient_ids")
                else patient_id(panel.sample_ids[i])
                for i in idx
            ],
            "er_context": [assign.loc[i, "er_context"] for i in idx],
            "ood_label": y,
            "primary_alpha": args.alpha,
        }
    )

    method_rows = []
    for method in METHODS:
        raw_test = raw_scores[method][idx]
        scaled_test = scaled_scores[method][idx]
        pval = conformal_p(scaled_scores[method][cal], scaled_test)
        cl = classify(y, pval, args.alpha)

        pred[f"raw_{method}"] = raw_test
        pred[f"scaled_{method}"] = scaled_test
        pred[f"p_{method}"] = pval
        pred[f"alarm_{method}"] = (pval <= args.alpha).astype(int)

        method_rows.append(
            dict(
                fold=fno,
                method=method,
                auroc=auc(y, scaled_test),
                auprc=ap(y, scaled_test),
                **cl,
            )
        )

    pred = pred.sort_values("cohort_index")
    pred.to_csv(pred_path, index=False)
    fold_metrics = pd.DataFrame(method_rows)
    fold_metrics.to_csv(metric_path, index=False)

    sm = {
        "build": BUILD,
        "fold": fno,
        "profile": args.profile,
        "n_reference_train_er_positive": len(train),
        "n_calibration_er_positive": len(cal),
        "n_outer_test_er_positive": len(test_id),
        "n_outer_test_er_negative": len(test_ood),
        "normalization_fit_on_reference_train_only": True,
        "edge_maps_fit_on_reference_train_only": True,
        "all_five_scores_fit_or_scaled_on_reference_train_only": True,
        "er_negative_used_for_fit_or_calibration": False,
        "cca_ridge": args.cca_ridge,
        "rho": args.rho,
        "nu": args.nu,
        "psi": args.psi,
        "prior_mean_weight": args.nu * args.psi,
        "selected_step_size": h,
        "sampler_runtime_sec": runtime,
        "sampler": dsm,
        "qbar_min_eigenvalue": qbar_min_eig,
        "map_projected_corr_min": float(audit.empirical_projected_corr.min()),
        "map_projected_corr_mean": float(audit.empirical_projected_corr.mean()),
        "empirical_covariance_audit": emp_cov_audit,
        "primary_alpha": args.alpha,
        "method_metrics": method_rows,
    }
    write_json(sum_path, sm)
    return pred, sm, fold_metrics


# =============================================================================
# End-to-end aggregation
# =============================================================================

def method_definitions() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "method": "raw_projected_magnitude",
                "uses_cca_maps": True,
                "uses_edge_contrasts": False,
                "uses_learned_edge_weights": False,
                "uses_joint_graph_likelihood": False,
                "definition": "sum_e[(a_ei^T z_i)^2 + (a_ej^T z_j)^2]",
                "purpose": "Tests whether raw magnitudes in the frozen CCA projections already explain the signal.",
            },
            {
                "method": "unweighted_cca_contrasts",
                "uses_cca_maps": True,
                "uses_edge_contrasts": True,
                "uses_learned_edge_weights": False,
                "uses_joint_graph_likelihood": False,
                "definition": "sum_e delta_e(z)^2",
                "purpose": "Tests whether the frozen CCA disagreements alone explain the signal.",
            },
            {
                "method": "independent_edge_precision",
                "uses_cca_maps": True,
                "uses_edge_contrasts": True,
                "uses_learned_edge_weights": True,
                "uses_joint_graph_likelihood": False,
                "definition": "rho||z||^2 + sum_e [1/Var_train(delta_e)] delta_e(z)^2",
                "purpose": "Key ablation: edge-specific marginal precision weighting without global graph coupling.",
            },
            {
                "method": "empirical_covariance",
                "uses_cca_maps": False,
                "uses_edge_contrasts": False,
                "uses_learned_edge_weights": False,
                "uses_joint_graph_likelihood": False,
                "definition": "z^T Sigma_train^{-1} z",
                "purpose": "Tests whether ordinary full sample-covariance energy already explains the signal.",
            },
            {
                "method": "proposed_mapped_graph",
                "uses_cca_maps": True,
                "uses_edge_contrasts": True,
                "uses_learned_edge_weights": True,
                "uses_joint_graph_likelihood": True,
                "definition": "z^T Qbar_A z, Qbar_A=rho I+sum_e wbar_e b_e b_e^T",
                "purpose": "Proposed jointly inferred mapped graph score.",
            },
        ]
    )


def run(args) -> None:
    out = (
        REPO_ROOT
        / (
            args.output_dir
            or f"results/experiment_E/five_score_ablation_{args.profile}"
        )
    ).resolve()
    out.mkdir(parents=True, exist_ok=True)

    print("EXPERIMENT E -- FIVE-SCORE OUTER-CROSSFIT ABLATION")
    print("repo:", REPO_ROOT)
    print("output:", out)
    print("build:", BUILD)
    print("methods:", ", ".join(METHODS))

    method_definitions().to_csv(out / "score_method_definitions.csv", index=False)

    expr = data.ensure_expression_file(
        REPO_ROOT,
        args.expression_path,
        not args.no_ssl_verify,
    )
    panel = data.load_primary_panel(expr)
    if not hasattr(panel, "raw_expression"):
        raise AttributeError(
            "panel.raw_expression is required for training-only fold normalization"
        )

    clin_path = ensure_clinical_file(
        args.clinical_path,
        not args.no_ssl_verify,
    )
    clin = read_clinical(clin_path, args.er_field)
    assign = assign_er(panel, clin, args.er_field)
    assign.to_csv(out / "er_assignments.csv", index=False)

    edges = list(scaff.complete_graph_edges(core.M))
    if len(edges) != 10:
        raise RuntimeError(f"Expected K5=10 edges, got {len(edges)}")

    folds = outer_folds(assign, args.n_folds, args.outer_seed)
    er = assign.er_context.to_numpy(object)
    all_pos = np.flatnonzero(er == "ER-positive")

    manifest = []
    for f, spec in enumerate(folds, 1):
        manifest += [
            dict(
                fold=f,
                cohort_index=int(i),
                er_context="ER-positive",
                outer_role="test_id",
            )
            for i in spec["test_id"]
        ]
        manifest += [
            dict(
                fold=f,
                cohort_index=int(i),
                er_context="ER-negative",
                outer_role="test_ood",
            )
            for i in spec["test_ood"]
        ]
    pd.DataFrame(manifest).to_csv(out / "outer_fold_manifest.csv", index=False)

    preds = []
    sums = []
    fold_method_tabs = []
    for fidx, spec in enumerate(folds):
        pred, sm, fm = run_fold(
            fidx,
            spec,
            all_pos,
            panel,
            assign,
            edges,
            args,
            out,
        )
        preds.append(pred)
        sums.append(sm)
        fold_method_tabs.append(fm)

    oof = (
        pd.concat(preds, ignore_index=True)
        .sort_values("cohort_index")
        .reset_index(drop=True)
    )
    if oof.cohort_index.duplicated().any():
        raise RuntimeError("Duplicate OOF patient")
    expected = np.sort(
        assign.loc[assign.er_context.notna(), "cohort_index"].to_numpy(int)
    )
    got = np.sort(oof.cohort_index.to_numpy(int))
    if not np.array_equal(expected, got):
        raise RuntimeError("OOF patients do not exactly cover all ER-labeled patients")
    if len(oof) != 780:
        raise RuntimeError(f"Expected 780 OOF patients, got {len(oof)}")
    oof.to_csv(out / "outer_oof_predictions.csv", index=False)

    fold_method = pd.concat(fold_method_tabs, ignore_index=True)
    fold_method.to_csv(out / "outer_fold_method_metrics.csv", index=False)

    # Compact graph-sampler fold diagnostics for continuity with current analysis.
    fold_sampler_rows = []
    for s in sums:
        fold_sampler_rows.append(
            {
                "fold": s["fold"],
                "n_reference_train_er_positive": s[
                    "n_reference_train_er_positive"
                ],
                "n_calibration_er_positive": s["n_calibration_er_positive"],
                "n_test_er_positive": s["n_outer_test_er_positive"],
                "n_test_er_negative": s["n_outer_test_er_negative"],
                "selected_step_size": s["selected_step_size"],
                "max_split_rhat": s["sampler"]["max_split_rhat"],
                "min_ess": s["sampler"]["min_ess"],
                "production_acceptance": s["sampler"][
                    "mean_production_acceptance"
                ],
                "numerical_failure_rate": s["sampler"][
                    "max_numerical_failure_rate"
                ],
            }
        )
    pd.DataFrame(fold_sampler_rows).to_csv(
        out / "outer_fold_sampler_diagnostics.csv",
        index=False,
    )

    y = oof.ood_label.to_numpy(int)
    pooled_scores = {
        m: oof[f"scaled_{m}"].to_numpy(float)
        for m in METHODS
    }
    pooled_pvalues = {
        m: oof[f"p_{m}"].to_numpy(float)
        for m in METHODS
    }

    # Paired bootstrap method CIs + graph-minus-baseline differences.
    method_metrics, pairwise = paired_stratified_bootstrap(
        y,
        pooled_scores,
        args.bootstrap_reps,
        args.bootstrap_seed,
    )

    n_ood = int(np.sum(y == 1))
    n_id = int(np.sum(y == 0))
    operating_rows = []
    for method in METHODS:
        cl = classify(y, pooled_pvalues[method], args.alpha)
        tci = wilson(cl["tp"], n_ood)
        fci = wilson(cl["fp"], n_id)
        operating_rows.append(
            dict(
                method=method,
                primary_alpha=args.alpha,
                tp=cl["tp"],
                fp=cl["fp"],
                fn=cl["fn"],
                tn=cl["tn"],
                tpr=cl["tpr"],
                tpr_wilson95_low=tci[0],
                tpr_wilson95_high=tci[1],
                fpr=cl["fpr"],
                fpr_wilson95_low=fci[0],
                fpr_wilson95_high=fci[1],
                precision=cl["precision"],
                specificity=cl["specificity"],
            )
        )
    operating = pd.DataFrame(operating_rows)
    method_metrics = method_metrics.merge(operating, on="method", how="left")
    method_metrics.to_csv(out / "outer_method_metrics.csv", index=False)
    pairwise.to_csv(out / "outer_method_pairwise_vs_graph.csv", index=False)

    alpha_rows = []
    alpha_grid = sorted(set(tuple(args.alpha_grid) + (args.alpha,)))
    for method in METHODS:
        for a in alpha_grid:
            alpha_rows.append(
                {
                    "method": method,
                    "alpha": a,
                    **classify(y, pooled_pvalues[method], a),
                }
            )
    pd.DataFrame(alpha_rows).to_csv(
        out / "outer_conformal_alpha_sensitivity.csv",
        index=False,
    )

    summary = {
        "build": BUILD,
        "evaluation_design": {
            "type": "five-fold outer cross-fitted internal evaluation",
            "reference_population": "ER-positive",
            "contrast_population": "ER-negative",
            "n_outer_folds": args.n_folds,
            "graph": "K5 over five prespecified modules",
            "mapped_edge_dimension": 1,
            "normalization_fit_inside_each_fold": True,
            "CCA_maps_fit_inside_each_fold": True,
            "CCA_map_population": "ER-positive reference-training only",
            "graph_posterior_fit_population": "ER-positive reference-training only",
            "all_baseline_fit_population": "ER-positive reference-training only",
            "score_scaling_population": "ER-positive reference-training only",
            "conformal_calibration_population": "clean ER-positive only",
            "ER_negative_used_for_training_or_calibration": False,
            "methods": list(METHODS),
            "primary_alpha": args.alpha,
        },
        "method_definitions": method_definitions().to_dict("records"),
        "pooled_method_metrics": method_metrics.to_dict("records"),
        "paired_graph_minus_baseline": pairwise.to_dict("records"),
        "data_provenance": {
            "expression_path": str(Path(expr).resolve()),
            "expression_sha256": file_sha256(Path(expr)),
            "clinical_path": str(clin_path.resolve()),
            "clinical_sha256": file_sha256(clin_path),
            "clinical_er_field": args.er_field,
            "n_primary_tumors": int(panel.selected_n),
            "n_er_positive": 601,
            "n_er_negative": 179,
            "n_er_missing": 317,
        },
        "hyperparameters": {
            "cca_ridge": args.cca_ridge,
            "rho": args.rho,
            "nu": args.nu,
            "psi": args.psi,
            "prior_mean_weight": args.nu * args.psi,
            "outer_seed": args.outer_seed,
            "inner_seed_base": args.seed,
            "calibration_fraction": args.calibration_fraction,
            "bootstrap_reps": args.bootstrap_reps,
            "bootstrap_seed": args.bootstrap_seed,
        },
        "folds": sums,
        "interpretation": (
            "Leakage-controlled ablation of the current mapped-graph patient "
            "pipeline. All five scores share identical folds, training-only "
            "normalization, and clean ER+ calibration."
        ),
    }
    write_json(out / "outer_summary.json", summary)

    print("\nFINAL FIVE-SCORE OOF RESULTS")
    print("----------------------------")
    display_cols = [
        "method",
        "auroc",
        "auroc_ci95_low",
        "auroc_ci95_high",
        "auprc",
        "auprc_ci95_low",
        "auprc_ci95_high",
        "tpr",
        "fpr",
        "precision",
    ]
    print(method_metrics[display_cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\nPAIRED GRAPH - BASELINE DIFFERENCES")
    print("-----------------------------------")
    print(pairwise.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\noutputs:", out)


# =============================================================================
# CLI
# =============================================================================

def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Five-score ablation using the current fold-specific scalar "
            "mapped-edge TCGA patient pipeline"
        )
    )
    p.add_argument(
        "--profile",
        choices=("smoke", "pilot", "paper"),
        default="smoke",
    )
    p.add_argument("--output-dir", default=None)
    p.add_argument("--expression-path", default=None)
    p.add_argument("--clinical-path", default=None)
    p.add_argument("--er-field", default=ER_FIELD)
    p.add_argument("--no-ssl-verify", action="store_true")

    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--outer-seed", type=int, default=20260828)
    p.add_argument("--seed", type=int, default=20260902)
    p.add_argument("--calibration-fraction", type=float, default=0.20)

    p.add_argument("--cca-ridge", type=float, default=0.05)
    p.add_argument("--rho", type=float, default=0.5)
    p.add_argument("--nu", type=float, default=3.0)
    p.add_argument("--psi", type=float, default=1 / 3)

    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--alpha-grid", type=parse_grid, default=ALPHA_GRID)
    p.add_argument("--bootstrap-reps", type=int, default=2000)
    p.add_argument("--bootstrap-seed", type=int, default=20260903)
    p.add_argument("--force", action="store_true")
    return p


def validate(args) -> None:
    if args.n_folds < 2:
        raise ValueError("n-folds must be >=2")
    if not 0.05 <= args.calibration_fraction <= 0.50:
        raise ValueError("calibration-fraction must lie in [0.05,0.50]")
    if not 0 < args.alpha < 1:
        raise ValueError("alpha must lie in (0,1)")
    if args.cca_ridge < 0 or args.rho <= 0 or args.nu <= 0 or args.psi <= 0:
        raise ValueError("Invalid positive hyperparameter")
    if args.bootstrap_reps < 100:
        raise ValueError("bootstrap-reps must be >=100")


if __name__ == "__main__":
    A = parser().parse_args()
    validate(A)
    run(A)
