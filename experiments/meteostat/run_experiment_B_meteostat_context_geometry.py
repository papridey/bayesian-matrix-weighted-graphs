"""
run_experiment_B_meteostat_context_geometry.py
==============================================
Algorithm 3 / Experiment B for the ICLR 2027 posterior-geometry paper.

Purpose
-------
Estimate and compare context-dependent matrix-valued graph posteriors for one
calendar year of Meteostat data using the same corrected posterior family and
exact product-AIRM ConeMALA kernel used by the controlled gene experiment.

The experiment uses:

* 8 fixed Bay-Area stations;
* d=4 variables per station: temperature, relative humidity, wind speed,
  pressure;
* a fixed symmetric geographic 3-nearest-neighbour scaffold (16 edges);
* 3-hour mean aggregation over 2023;
* training-only support transformation / standardization;
* training-only de-diurnalization;
* four training-fitted anomaly regimes;
* 12-hour persistence innovations Y_{t+12h}-Y_t;
* 19 posterior bundles:
    - global training raw,
    - global training anomaly,
    - global training 12-hour innovation,
    - raw + anomaly for 4 training regimes,
    - descriptive raw + anomaly for 4 seasons.

For each context c, the graph posterior is

    Q(W) = rho I + L(W),
    W_e ~ Wishart_d(nu, Psi),

with the canonical d=4 prior

    nu = d+2 = 6,
    Psi = I/nu = I/6,

so E[W_e]=I under the Wishart convention implemented by the shared core.

The script writes posterior diagnostics and the main structural outputs needed
for Algorithm 3:

    context_manifest.csv
    condition_diagnostics.csv
    geometry_pairwise_posterior_mean.csv
    geometry_edge_summaries.csv
    posterior_edge_reconfiguration.csv
    context_comparison_summary.csv
    directional_deformation_spectrum.csv
    posterior_edge_variable_modes.csv
    strongest_posterior_partial_correlations.csv
    station_conditional_uncertainty.csv
    variable_specific_effective_resistance.csv
    time_regime_season_labels.csv
    regime_centers_standardized.csv
    dediurnalization_diagnostic_summary.json
    experiment_summary.json

The posterior edge-reconfiguration table uses independently paired posterior
samples from two fitted contexts. Probabilities P(D_e > delta) are therefore
DESCRIPTIVE practical-effect probabilities, not literal posterior probabilities
that two continuous parameters are exactly unequal. Experiment A supplies the
known-truth calibration layer for interpreting the distance scale.

Important inferential distinction
---------------------------------
Regime posteriors are training-only. Seasonal posteriors use all observations
in each season and are therefore descriptive, not prospective forecast evidence.
All contexts use the SAME training-reference support transform and coordinate
standardization; contexts are deliberately not standardized separately.

Expected repository layout
--------------------------

gene_module_posterior_geometry/
├── src/
│   └── gene_module_conemala_core.py
├── experiments/
│   └── meteostat/
│       └── run_experiment_B_meteostat_context_geometry.py
├── data/
│   └── meteostat/
└── results/
    └── experiment_B/

Run from repository root
------------------------

1. Smoke test (all preprocessing + 3 global posterior contexts only):

    python3 -u experiments/meteostat/run_experiment_B_meteostat_context_geometry.py \
        --profile smoke

2. Full 19-context pilot:

    python3 -u experiments/meteostat/run_experiment_B_meteostat_context_geometry.py \
        --profile pilot

3. Paper run only after pilot diagnostics are satisfactory:

    python3 -u experiments/meteostat/run_experiment_B_meteostat_context_geometry.py \
        --profile paper

Use an existing CSV explicitly:

    python3 -u experiments/meteostat/run_experiment_B_meteostat_context_geometry.py \
        --profile pilot \
        --csv /absolute/path/to/sf_hourly_meteostat_one_year.csv

The script downloads the official Meteostat annual station dumps only when the
requested CSV does not already exist.

Dependencies
------------
    numpy
    pandas
    scipy

No forecasting neural network is trained here. Experiment B is intentionally a
structural posterior-geometry experiment.


REVISION FOR ROBUST PILOT/PAPER EXECUTION
-----------------------------------------
- Pilot retained length is 1500 per chain by default.
- A failed diagnostic gate no longer aborts the 19-context experiment.
- Every completed context writes its posterior and sampler diagnostics.
- Failed contexts are listed in failed_contexts.csv.
- Unexpected per-context exceptions are recorded in fit_failure.json and the
  experiment continues.
- Only contexts satisfying the prespecified diagnostic gate are used in
  geometry, deformation, directional, partial-correlation, uncertainty, and
  effective-resistance summaries.
- condition_diagnostics.csv is updated after every attempted context.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import math
import shutil
import sys
import time
import urllib.error
import urllib.request
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import eigh as generalized_eigh
from scipy.optimize import linear_sum_assignment


Array = np.ndarray
Edge = Tuple[int, int]
SEASON_ORDER = ("winter", "spring", "summer", "autumn")
VARIABLE_COLUMNS = ("temp", "rhum", "wspd", "pres")
VARIABLE_NAMES = (
    "temperature",
    "relative_humidity",
    "wind_speed",
    "pressure",
)


# =============================================================================
# Repository / shared corrected core
# =============================================================================


def find_repo_root(start: Path) -> Path:
    start = start.resolve()
    candidates = [start, *start.parents]
    for candidate in candidates:
        if (candidate / "src" / "gene_module_conemala_core.py").exists():
            return candidate
    raise FileNotFoundError(
        "Could not find src/gene_module_conemala_core.py above the current "
        "working directory. Run from the gene_module_posterior_geometry repo."
    )


try:
    _START = Path(__file__).resolve().parent
except NameError:  # Jupyter execution
    _START = Path.cwd()

REPO_ROOT = find_repo_root(_START)
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    import gene_module_conemala_core as core
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "Could not import src/gene_module_conemala_core.py."
    ) from exc


# =============================================================================
# Fixed Meteostat station set
# =============================================================================

STATIONS: Dict[str, Dict[str, object]] = {
    "72493": {
        "name": "Metro Oakland International Airport",
        "latitude": 37.7167,
        "longitude": -122.2333,
    },
    "72494": {
        "name": "San Francisco Airport",
        "latitude": 37.6167,
        "longitude": -122.3667,
    },
    "72585": {
        "name": "Hayward / Russell City",
        "latitude": 37.6589,
        "longitude": -122.1218,
    },
    "BFY6K": {
        "name": "Concord Buchanan Field",
        "latitude": 37.99167,
        "longitude": -122.05194,
    },
    "KDVO0": {
        "name": "Novato / Burdell",
        "latitude": 38.1436,
        "longitude": -122.5561,
    },
    "KHAF0": {
        "name": "Half Moon Bay / El Granada Mobile Home Park",
        "latitude": 37.5134,
        "longitude": -122.5012,
    },
    "KPAO0": {
        "name": "Palo Alto / Runnymeade (Historical)",
        "latitude": 37.4611,
        "longitude": -122.1150,
    },
    "KSQL0": {
        "name": "San Carlos / Silver Penny Mobile Home Park",
        "latitude": 37.5119,
        "longitude": -122.2494,
    },
}
STATION_ORDER = tuple(STATIONS.keys())
BASE_URL = "https://data.meteostat.net/hourly/{year}/{station}.csv.gz"


# =============================================================================
# Configuration
# =============================================================================


@dataclass(frozen=True)
class ExperimentBConfig:
    profile: str
    csv_path: str
    output_dir: str
    start_date: str
    end_date: str
    sampling_hours: int
    history_length: int
    innovation_hours: int
    train_fraction: float
    calibration_fraction: float
    knn_k: int
    n_regimes: int
    regime_tendency_hours: float
    regime_smoothing_hours: float
    minimum_posterior_fields: int
    rho: float
    nu: float
    psi_scale: float
    n_chains: int
    burn_in: int
    retained: int
    thin: int
    h_at_n200: float
    pilot_burn: int
    pilot_retained: int
    pilot_max_attempts: int
    comparison_draws: int
    structural_draw_cap: int
    practical_deltas: Tuple[float, ...]
    rhat_threshold: float
    min_ess_threshold: float
    saved_draw_cap: int
    seed: int
    full_contexts: bool
    force: bool

    @property
    def d(self) -> int:
        return len(VARIABLE_NAMES)

    @property
    def psi(self) -> Array:
        return self.psi_scale * np.eye(self.d)

    def initial_step(self, n_obs: int) -> float:
        # Information-scaling starting rule; pilot acceptance tuning then freezes h.
        return float(
            np.clip(
                self.h_at_n200 * 200.0 / max(float(n_obs), 1.0),
                2.0e-5,
                2.0e-2,
            )
        )

    def validate(self) -> None:
        if self.profile not in {"smoke", "pilot", "paper"}:
            raise ValueError("profile must be smoke, pilot, or paper")
        if self.sampling_hours <= 0:
            raise ValueError("sampling_hours must be positive")
        if self.history_length < 1:
            raise ValueError("history_length must be positive")
        if self.innovation_hours % self.sampling_hours != 0:
            raise ValueError("innovation_hours must be divisible by sampling_hours")
        if not (0.0 < self.train_fraction < 1.0):
            raise ValueError("invalid train_fraction")
        if not (0.0 < self.calibration_fraction < 1.0):
            raise ValueError("invalid calibration_fraction")
        if self.train_fraction + self.calibration_fraction >= 1.0:
            raise ValueError("train + calibration fractions must be < 1")
        if self.n_regimes < 2:
            raise ValueError("use at least two regimes")
        if self.rho <= 0.0:
            raise ValueError("rho must be positive")
        if self.nu <= self.d - 1:
            raise ValueError("Wishart nu must exceed d-1")
        if self.psi_scale <= 0.0:
            raise ValueError("psi_scale must be positive")
        if self.n_chains < 2:
            raise ValueError("at least two chains are required")
        if self.burn_in < 0 or self.retained < 2 or self.thin < 1:
            raise ValueError("invalid MCMC configuration")
        if self.h_at_n200 <= 0.0:
            raise ValueError("h_at_n200 must be positive")
        if self.comparison_draws < 10 or self.structural_draw_cap < 10:
            raise ValueError("draw caps are too small")
        if any(delta <= 0.0 for delta in self.practical_deltas):
            raise ValueError("practical deltas must be positive")


def make_config(args: argparse.Namespace) -> ExperimentBConfig:
    d = len(VARIABLE_NAMES)
    nu = float(d + 2)
    psi_scale = 1.0 / nu

    if args.profile == "smoke":
        defaults = dict(
            n_chains=2,
            burn_in=40,
            retained=80,
            thin=1,
            pilot_burn=20,
            pilot_retained=30,
            pilot_max_attempts=3,
            comparison_draws=100,
            structural_draw_cap=80,
            rhat_threshold=2.0,
            min_ess_threshold=5.0,
            saved_draw_cap=160,
            full_contexts=False,
        )
    elif args.profile == "pilot":
        defaults = dict(
            n_chains=4,
            burn_in=500,
            retained=3000,
            thin=2,
            pilot_burn=120,
            pilot_retained=80,
            pilot_max_attempts=6,
            comparison_draws=1500,
            structural_draw_cap=800,
            rhat_threshold=1.05,
            min_ess_threshold=400.0,
            saved_draw_cap=2500,
            full_contexts=True,
        )
    else:
        defaults = dict(
            n_chains=4,
            burn_in=2000,
            retained=4000,
            thin=5,
            pilot_burn=200,
            pilot_retained=120,
            pilot_max_attempts=7,
            comparison_draws=4000,
            structural_draw_cap=2000,
            rhat_threshold=1.05,
            min_ess_threshold=400.0,
            saved_draw_cap=5000,
            full_contexts=True,
        )

    for key in (
        "n_chains",
        "burn_in",
        "retained",
        "thin",
        "comparison_draws",
        "structural_draw_cap",
        "saved_draw_cap",
    ):
        value = getattr(args, key, None)
        if value is not None:
            defaults[key] = value

    cfg = ExperimentBConfig(
        profile=args.profile,
        csv_path=str(args.csv),
        output_dir=str(args.output_dir),
        start_date=args.start_date,
        end_date=args.end_date,
        sampling_hours=int(args.sampling_hours),
        history_length=int(args.history),
        innovation_hours=int(args.innovation_hours),
        train_fraction=float(args.train_fraction),
        calibration_fraction=float(args.calibration_fraction),
        knn_k=int(args.knn_k),
        n_regimes=int(args.n_regimes),
        regime_tendency_hours=float(args.regime_tendency_hours),
        regime_smoothing_hours=float(args.regime_smoothing_hours),
        minimum_posterior_fields=int(args.minimum_posterior_fields),
        rho=float(args.rho),
        nu=nu,
        psi_scale=psi_scale,
        n_chains=int(defaults["n_chains"]),
        burn_in=int(defaults["burn_in"]),
        retained=int(defaults["retained"]),
        thin=int(defaults["thin"]),
        h_at_n200=float(args.h_at_n200),
        pilot_burn=int(defaults["pilot_burn"]),
        pilot_retained=int(defaults["pilot_retained"]),
        pilot_max_attempts=int(defaults["pilot_max_attempts"]),
        comparison_draws=int(defaults["comparison_draws"]),
        structural_draw_cap=int(defaults["structural_draw_cap"]),
        practical_deltas=tuple(float(x) for x in args.practical_deltas),
        rhat_threshold=float(defaults["rhat_threshold"]),
        min_ess_threshold=float(defaults["min_ess_threshold"]),
        saved_draw_cap=int(defaults["saved_draw_cap"]),
        seed=int(args.seed),
        full_contexts=bool(defaults["full_contexts"]),
        force=bool(args.force),
    )
    cfg.validate()
    return cfg


# =============================================================================
# Generic utilities
# =============================================================================


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(value)
    return value


def write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(json_safe(dict(payload)), handle, indent=2)


def stable_name_seed(name: str, base_seed: int) -> int:
    value = int(base_seed) % 2_000_000_011
    for byte in name.encode("utf-8"):
        value = (value * 257 + int(byte)) % 2_000_000_011
    return int(value)


def hash_array(values: Array) -> str:
    a = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    h = hashlib.sha256()
    h.update(str(a.shape).encode("utf-8"))
    h.update(a.tobytes())
    return h.hexdigest()


def capped_indices(count: int, cap: int, seed: int) -> Array:
    if count <= cap:
        return np.arange(count, dtype=int)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(count, size=cap, replace=False))


# =============================================================================
# Meteostat download / raw CSV construction
# =============================================================================


def download_with_retries(url: str, destination: Path, retries: int = 4) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "ICLR2027-Meteostat-Posterior-Geometry/1.0"},
    )
    last_error: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            print(f"Downloading {url} (attempt {attempt}/{retries})")
            with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
            if temporary.stat().st_size == 0:
                raise RuntimeError("downloaded file is empty")
            temporary.replace(destination)
            return
        except (urllib.error.URLError, urllib.error.HTTPError, OSError, RuntimeError) as exc:
            last_error = exc
            if temporary.exists():
                temporary.unlink()
            if attempt < retries:
                time.sleep(2 ** (attempt - 1))
    raise RuntimeError(f"Could not download {url}") from last_error


def construct_time_column(raw: pd.DataFrame) -> pd.Series:
    lower = {str(c).strip().lower(): c for c in raw.columns}
    for candidate in ("time", "date", "datetime"):
        if candidate in lower:
            return pd.to_datetime(raw[lower[candidate]], errors="coerce", utc=True).dt.tz_convert(None)
    parts = {"year", "month", "day", "hour"}
    if parts.issubset(lower):
        return pd.to_datetime(
            {
                "year": pd.to_numeric(raw[lower["year"]], errors="coerce"),
                "month": pd.to_numeric(raw[lower["month"]], errors="coerce"),
                "day": pd.to_numeric(raw[lower["day"]], errors="coerce"),
                "hour": pd.to_numeric(raw[lower["hour"]], errors="coerce"),
            },
            errors="coerce",
            utc=True,
        ).dt.tz_convert(None)
    raise ValueError("Could not identify time fields in Meteostat annual dump")


def normalize_meteostat_dump(raw: pd.DataFrame, station: str) -> pd.DataFrame:
    raw = raw.copy()
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    aliases = {
        "temperature": "temp",
        "humidity": "rhum",
        "windspeed": "wspd",
        "pressure": "pres",
    }
    raw = raw.rename(columns={a: b for a, b in aliases.items() if a in raw.columns and b not in raw.columns})
    raw["time"] = construct_time_column(raw)
    raw["station"] = str(station)
    for column in VARIABLE_COLUMNS:
        if column not in raw.columns:
            raw[column] = np.nan
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    return raw[["station", "time", *VARIABLE_COLUMNS]].dropna(subset=["station", "time"])


def ensure_one_year_csv(csv_path: Path, cache_dir: Path, start_date: str, end_date: str) -> Path:
    if csv_path.exists() and csv_path.stat().st_size > 0:
        return csv_path

    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    years = range(start.year, (end - pd.Timedelta(seconds=1)).year + 1)
    pieces: List[pd.DataFrame] = []

    print(f"CSV not found at {csv_path}; building it from official Meteostat dumps.")
    for station in STATION_ORDER:
        for year in years:
            cached = cache_dir / "hourly" / str(year) / f"{station}.csv.gz"
            if not cached.exists() or cached.stat().st_size == 0:
                download_with_retries(BASE_URL.format(year=year, station=station), cached)
            raw = pd.read_csv(cached, compression="gzip", low_memory=False)
            pieces.append(normalize_meteostat_dump(raw, station))

    frame = pd.concat(pieces, ignore_index=True)
    frame = frame[(frame["time"] >= start) & (frame["time"] < end)].copy()
    frame = (
        frame.groupby(["station", "time"], as_index=False)[list(VARIABLE_COLUMNS)]
        .mean()
        .sort_values(["station", "time"])
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    print(f"Built {csv_path} with {len(frame)} rows.")
    return csv_path


# =============================================================================
# Prepared one-year field and geographic graph
# =============================================================================


@dataclass
class MeteostatDataset:
    y_physical: Array
    times: pd.DatetimeIndex
    station_ids: Tuple[str, ...]
    station_names: Tuple[str, ...]
    variable_names: Tuple[str, ...]
    coordinates: Array
    edges: Tuple[Edge, ...]
    edge_distances_km: Array


def haversine_distance_matrix(coordinates: Array) -> Array:
    coordinates = np.asarray(coordinates, dtype=float)
    latitude = np.radians(coordinates[:, 0])
    longitude = np.radians(coordinates[:, 1])
    dlat = latitude[:, None] - latitude[None, :]
    dlon = longitude[:, None] - longitude[None, :]
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(latitude[:, None])
        * np.cos(latitude[None, :])
        * np.sin(dlon / 2.0) ** 2
    )
    return 2.0 * 6371.0088 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def symmetric_knn_graph(coordinates: Array, k: int) -> Tuple[Tuple[Edge, ...], Array]:
    distances = haversine_distance_matrix(coordinates)
    m = len(coordinates)
    if not 1 <= k < m:
        raise ValueError(f"k must satisfy 1 <= k < {m}")
    edge_set = set()
    for i in range(m):
        for j in np.argsort(distances[i])[1 : k + 1]:
            edge_set.add((min(i, int(j)), max(i, int(j))))
    edges = tuple(sorted(edge_set))
    edge_distances = np.asarray([distances[i, j] for i, j in edges], dtype=float)
    return edges, edge_distances


def load_and_prepare_meteostat(csv_path: Path, cfg: ExperimentBConfig) -> MeteostatDataset:
    frame = pd.read_csv(csv_path)
    required = {"station", "time", *VARIABLE_COLUMNS}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Meteostat CSV is missing {missing}")

    frame = frame[["station", "time", *VARIABLE_COLUMNS]].copy()
    frame["station"] = frame["station"].astype(str)
    frame["time"] = pd.to_datetime(frame["time"], errors="coerce")
    for variable in VARIABLE_COLUMNS:
        frame[variable] = pd.to_numeric(frame[variable], errors="coerce")
    frame = frame.dropna(subset=["station", "time"])
    frame = frame[frame["station"].isin(STATION_ORDER)].copy()
    frame = frame[
        (frame["time"] >= pd.Timestamp(cfg.start_date))
        & (frame["time"] < pd.Timestamp(cfg.end_date))
    ].copy()
    frame = (
        frame.groupby(["station", "time"], as_index=False)[list(VARIABLE_COLUMNS)]
        .mean()
        .sort_values(["station", "time"])
    )

    station_frames: Dict[str, pd.DataFrame] = {}
    valid_sets: List[set] = []
    frequency = f"{cfg.sampling_hours}h"
    for station in STATION_ORDER:
        station_frame = (
            frame[frame["station"] == station]
            .set_index("time")[list(VARIABLE_COLUMNS)]
            .sort_index()
            .resample(frequency)
            .mean()
        )
        station_frames[station] = station_frame
        valid_sets.append(set(station_frame.dropna(subset=list(VARIABLE_COLUMNS)).index))

    if not valid_sets:
        raise RuntimeError("No Meteostat station data found")
    times = pd.DatetimeIndex(sorted(set.intersection(*valid_sets)))
    if len(times) < 100:
        raise RuntimeError("Too few complete 3-hour fields after intersection")
    y = np.stack(
        [station_frames[station].loc[times, list(VARIABLE_COLUMNS)].to_numpy(dtype=float) for station in STATION_ORDER],
        axis=1,
    )
    if not np.all(np.isfinite(y)):
        raise RuntimeError("Prepared field contains nonfinite values")

    coordinates = np.asarray(
        [[STATIONS[s]["latitude"], STATIONS[s]["longitude"]] for s in STATION_ORDER],
        dtype=float,
    )
    edges, edge_distances = symmetric_knn_graph(coordinates, cfg.knn_k)
    station_names = tuple(str(STATIONS[s]["name"]) for s in STATION_ORDER)

    return MeteostatDataset(
        y_physical=y,
        times=times,
        station_ids=STATION_ORDER,
        station_names=station_names,
        variable_names=VARIABLE_NAMES,
        coordinates=coordinates,
        edges=edges,
        edge_distances_km=edge_distances,
    )


# =============================================================================
# Support transform, standardization, de-diurnalization
# =============================================================================


class MeteostatSupportTransform:
    def __init__(self, humidity_epsilon: float = 1e-3, wind_scale: float = 10.0, wind_floor: float = 0.1):
        self.humidity_epsilon = float(humidity_epsilon)
        self.wind_scale = float(wind_scale)
        self.wind_floor = float(wind_floor)

    @staticmethod
    def inverse_softplus(x: Array) -> Array:
        x = np.asarray(x, dtype=float)
        if np.any(x <= 0.0):
            raise ValueError("inverse softplus requires positive x")
        out = np.empty_like(x)
        moderate = x <= 20.0
        out[moderate] = np.log(np.expm1(x[moderate]))
        out[~moderate] = x[~moderate] + np.log1p(-np.exp(-x[~moderate]))
        return out

    def forward(self, y: Array) -> Array:
        values = np.asarray(y, dtype=float).copy()
        humidity = np.clip(
            values[..., 1] / 100.0,
            self.humidity_epsilon,
            1.0 - self.humidity_epsilon,
        )
        values[..., 1] = np.log(humidity / (1.0 - humidity))
        wind = np.maximum(values[..., 2], self.wind_floor)
        values[..., 2] = self.inverse_softplus(wind / self.wind_scale)
        return values


@dataclass
class FieldStandardizer:
    mean: Array
    std: Array

    @classmethod
    def fit(cls, y_train: Array) -> "FieldStandardizer":
        mean = np.mean(y_train, axis=0)
        std = np.std(y_train, axis=0, ddof=1)
        std = np.where(np.isfinite(std) & (std > 1e-8), std, 1.0)
        return cls(mean=mean, std=std)

    def transform(self, y: Array) -> Array:
        return (np.asarray(y, dtype=float) - self.mean) / self.std


@dataclass
class DiurnalClimatology:
    mean_by_hour: Array
    count_by_hour: Array
    global_mean: Array

    @classmethod
    def fit(cls, y_train: Array, times: Sequence[object]) -> "DiurnalClimatology":
        values = np.asarray(y_train, dtype=float)
        time_index = pd.DatetimeIndex(pd.to_datetime(times))
        global_mean = np.mean(values, axis=0)
        means = np.repeat(global_mean[None, :, :], 24, axis=0)
        counts = np.zeros(24, dtype=int)
        for hour in range(24):
            idx = np.where(time_index.hour.to_numpy() == hour)[0]
            counts[hour] = len(idx)
            if len(idx):
                means[hour] = np.mean(values[idx], axis=0)
        return cls(mean_by_hour=means, count_by_hour=counts, global_mean=global_mean)

    def transform(self, y: Array, times: Sequence[object]) -> Array:
        hours = pd.DatetimeIndex(pd.to_datetime(times)).hour.to_numpy()
        return np.asarray(y, dtype=float) - self.mean_by_hour[hours]


# =============================================================================
# Chronological pairs and 12-hour persistence innovation
# =============================================================================


@dataclass
class ForecastPairs:
    residuals: Array
    anchors: Array
    futures: Array
    anchor_indices: Array


def chronological_split_indices(t_len: int, cfg: ExperimentBConfig) -> Tuple[int, int]:
    train_end = int(math.floor(cfg.train_fraction * t_len))
    cal_end = int(math.floor((cfg.train_fraction + cfg.calibration_fraction) * t_len))
    return train_end, cal_end


def build_forecast_pairs(
    y_std: Array,
    times: pd.DatetimeIndex,
    start: int,
    end: int,
    history_length: int,
    k_tau: int,
    expected_step_hours: float,
) -> ForecastPairs:
    t_len, m, d = y_std.shape
    first_anchor = start + history_length - 1
    last_anchor = end - k_tau - 1
    residuals: List[Array] = []
    anchors: List[Array] = []
    futures: List[Array] = []
    indices: List[int] = []

    for t in range(first_anchor, last_anchor + 1):
        segment = times[t - history_length + 1 : t + k_tau + 1]
        if len(segment) != history_length + k_tau:
            continue
        gaps = np.diff(segment.asi8) / 3.6e12
        if not np.allclose(gaps, expected_step_hours, atol=1e-8, rtol=0.0):
            continue
        anchor = y_std[t].reshape(m * d)
        future = y_std[t + k_tau].reshape(m * d)
        anchors.append(anchor)
        futures.append(future)
        residuals.append(future - anchor)
        indices.append(t)

    return ForecastPairs(
        residuals=np.asarray(residuals, dtype=float),
        anchors=np.asarray(anchors, dtype=float),
        futures=np.asarray(futures, dtype=float),
        anchor_indices=np.asarray(indices, dtype=int),
    )


# =============================================================================
# Regime features and deterministic k-means
# =============================================================================


def causal_rolling_average(features: Array, window_steps: int) -> Array:
    if window_steps <= 1:
        return np.asarray(features, dtype=float).copy()
    return pd.DataFrame(features).rolling(window_steps, min_periods=1).mean().to_numpy(dtype=float)


def lagged_tendency(values: Array, times: Sequence[object], lag_steps: int, expected_step_hours: float) -> Array:
    x = np.asarray(values, dtype=float)
    timestamps = pd.DatetimeIndex(pd.to_datetime(times))
    tendency = np.zeros_like(x)
    expected_lag = lag_steps * expected_step_hours
    for index in range(lag_steps, len(x)):
        elapsed = (timestamps[index] - timestamps[index - lag_steps]).total_seconds() / 3600.0
        if np.isclose(elapsed, expected_lag, atol=1e-8, rtol=0.0):
            tendency[index] = x[index] - x[index - lag_steps]
    return tendency


def build_raw_regime_features(y_std: Array, times: Sequence[object], expected_step_hours: float) -> Array:
    y = np.asarray(y_std, dtype=float)
    mean = np.mean(y, axis=1)
    spatial_std = np.std(y, axis=1)
    spatial_range = np.ptp(y, axis=1)
    tendency = lagged_tendency(mean, times, 1, expected_step_hours)
    blocks = [mean, spatial_std, spatial_range, tendency]
    if y.shape[2] >= 3:
        blocks.append(np.max(y[:, :, 2], axis=1, keepdims=True))
    if y.shape[2] >= 4:
        blocks.append(np.min(y[:, :, 3], axis=1, keepdims=True))
    blocks.append(np.linalg.norm(tendency, axis=1, keepdims=True))
    return np.concatenate(blocks, axis=1)


def build_anomaly_regime_features(
    y_anomaly: Array,
    times: Sequence[object],
    expected_step_hours: float,
    tendency_hours: float,
    smoothing_hours: float,
) -> Tuple[Array, List[str]]:
    y = np.asarray(y_anomaly, dtype=float)
    tendency_steps_float = tendency_hours / expected_step_hours
    tendency_steps = int(round(tendency_steps_float))
    if not np.isclose(tendency_steps_float, tendency_steps):
        raise ValueError("regime_tendency_hours must be an integer multiple of sampling_hours")
    smoothing_steps = max(1, int(round(smoothing_hours / expected_step_hours)))

    spatial_mean = np.mean(y, axis=1)
    spatial_std = np.std(y, axis=1)
    spatial_range = np.ptp(y, axis=1)
    tendency = lagged_tendency(spatial_mean, times, tendency_steps, expected_step_hours)
    blocks: List[Array] = [spatial_mean, spatial_std, spatial_range, tendency]
    names: List[str] = []
    for prefix in (
        "spatial_mean_anomaly",
        "spatial_std_anomaly",
        "spatial_range_anomaly",
        f"tendency_{int(tendency_hours)}h",
    ):
        for variable in VARIABLE_NAMES:
            names.append(f"{prefix}_{variable}")
    blocks.append(np.max(y[:, :, 2], axis=1, keepdims=True))
    names.append("maximum_wind_anomaly")
    blocks.append(np.min(y[:, :, 3], axis=1, keepdims=True))
    names.append("minimum_pressure_anomaly")
    blocks.append(np.linalg.norm(tendency, axis=1, keepdims=True))
    names.append(f"tendency_norm_{int(tendency_hours)}h")
    features = causal_rolling_average(np.concatenate(blocks, axis=1), smoothing_steps)
    return features, names


@dataclass
class KMeansModel:
    centers: Array
    feature_mean: Array
    feature_std: Array
    label_order: Array

    def transform(self, features: Array) -> Array:
        z = (np.asarray(features, dtype=float) - self.feature_mean) / self.feature_std
        distances = np.sum((z[:, None, :] - self.centers[None, :, :]) ** 2, axis=2)
        raw = np.argmin(distances, axis=1)
        inverse = np.empty_like(self.label_order)
        inverse[self.label_order] = np.arange(len(self.label_order))
        return inverse[raw]


def fit_kmeans_regimes(train_features: Array, n_regimes: int, seed: int, max_iter: int = 200) -> KMeansModel:
    x = np.asarray(train_features, dtype=float)
    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0, ddof=1)
    std = np.where(std > 1e-8, std, 1.0)
    z = (x - mean) / std
    rng = np.random.default_rng(seed)

    centers = [z[rng.integers(0, len(z))]]
    for _ in range(1, n_regimes):
        dist2 = np.min(
            np.stack([np.sum((z - c) ** 2, axis=1) for c in centers], axis=1),
            axis=1,
        )
        probabilities = dist2 / max(float(np.sum(dist2)), 1e-12)
        centers.append(z[rng.choice(len(z), p=probabilities)])
    centers_array = np.asarray(centers, dtype=float)
    labels = np.full(len(z), -1, dtype=int)

    for _ in range(max_iter):
        distances = np.sum((z[:, None, :] - centers_array[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(distances, axis=1)
        new_centers = centers_array.copy()
        for cluster in range(n_regimes):
            members = z[new_labels == cluster]
            if len(members) == 0:
                new_centers[cluster] = z[np.argmax(np.min(distances, axis=1))]
            else:
                new_centers[cluster] = np.mean(members, axis=0)
        if np.array_equal(new_labels, labels) and np.allclose(new_centers, centers_array):
            centers_array = new_centers
            break
        labels = new_labels
        centers_array = new_centers

    center_temperature = centers_array[:, 0] * std[0] + mean[0]
    order = np.argsort(center_temperature)
    return KMeansModel(centers_array, mean, std, order)


def regime_names(n_regimes: int) -> Tuple[str, ...]:
    return tuple(f"weather_regime_{i}" for i in range(n_regimes))


def season_labels(times: Sequence[object]) -> Array:
    out = []
    for value in pd.DatetimeIndex(pd.to_datetime(times)):
        if value.month in (12, 1, 2):
            out.append("winter")
        elif value.month in (3, 4, 5):
            out.append("spring")
        elif value.month in (6, 7, 8):
            out.append("summer")
        else:
            out.append("autumn")
    return np.asarray(out, dtype=object)


def cramers_v(hours: Array, labels: Array) -> float:
    counts = pd.crosstab(pd.Series(hours), pd.Series(labels)).to_numpy(dtype=float)
    n = float(np.sum(counts))
    if n <= 0.0:
        return float("nan")
    row = counts.sum(axis=1, keepdims=True)
    col = counts.sum(axis=0, keepdims=True)
    expected = row @ col / n
    valid = expected > 0.0
    chi2 = float(np.sum(((counts - expected) ** 2 / np.where(valid, expected, 1.0))[valid]))
    dimension = min(counts.shape[0] - 1, counts.shape[1] - 1)
    return float(np.sqrt((chi2 / n) / dimension)) if dimension > 0 else float("nan")


# =============================================================================
# Posterior context construction
# =============================================================================


@dataclass
class ContextSpec:
    name: str
    data: Array
    indices: Array
    scope: str
    interpretation: str


@dataclass
class PosteriorBundle:
    name: str
    weights: Array                  # saved/capped pooled draws, (S,E,d,d)
    mean_weight: Array
    mean_precision: Array
    diagnostics: Dict[str, object]
    n_fields: int
    selected_step: float
    data_hash: str


def build_contexts(
    y_raw: Array,
    y_anomaly: Array,
    innovation_fields: Array,
    train_end: int,
    regime_labels_all: Array,
    seasons: Array,
    cfg: ExperimentBConfig,
) -> List[ContextSpec]:
    contexts: List[ContextSpec] = [
        ContextSpec(
            "global_train_raw",
            y_raw,
            np.arange(train_end),
            "training-only",
            "training geometry including diurnal/baseline structure",
        ),
        ContextSpec(
            "global_train_anomaly",
            y_anomaly,
            np.arange(train_end),
            "training-only",
            "training geometry after training-only hourly climatology removal",
        ),
        ContextSpec(
            "global_train_innovation",
            innovation_fields,
            np.arange(len(innovation_fields)),
            "training-only",
            f"{cfg.innovation_hours}-hour persistence-innovation geometry",
        ),
    ]

    if not cfg.full_contexts:
        return contexts

    names = regime_names(cfg.n_regimes)
    for regime_index, regime_name in enumerate(names):
        idx = np.where((np.arange(len(y_raw)) < train_end) & (regime_labels_all == regime_index))[0]
        contexts.extend(
            [
                ContextSpec(
                    f"train_{regime_name}_raw",
                    y_raw,
                    idx,
                    "training-only",
                    f"raw fields in training-fitted anomaly regime {regime_index}",
                ),
                ContextSpec(
                    f"train_{regime_name}_anomaly",
                    y_anomaly,
                    idx,
                    "training-only",
                    f"de-diurnalized fields in training-fitted anomaly regime {regime_index}",
                ),
            ]
        )

    for season in SEASON_ORDER:
        idx = np.where(seasons == season)[0]
        contexts.extend(
            [
                ContextSpec(
                    f"descriptive_{season}_raw",
                    y_raw,
                    idx,
                    "full-year descriptive",
                    f"all {season} raw fields; not prospective",
                ),
                ContextSpec(
                    f"descriptive_{season}_anomaly",
                    y_anomaly,
                    idx,
                    "full-year descriptive",
                    f"all {season} de-diurnalized fields; not prospective",
                ),
            ]
        )
    return contexts


# =============================================================================
# Exact ConeMALA fit with target-specific fixed-step pilot and resumability
# =============================================================================


def identity_airm_jitter(e_count: int, d: int, rng: np.random.Generator, scale: float = 0.10) -> Array:
    blocks = []
    for _ in range(e_count):
        tangent = scale * core.sample_standard_symmetric(d, rng)
        blocks.append(core.sym_expm(tangent))
    return np.asarray(blocks, dtype=float)


def jitter_around(center: Array, rng: np.random.Generator, scale: float = 0.06) -> Array:
    result = np.empty_like(center)
    for e, block in enumerate(center):
        root, _ = core.spd_sqrt_and_inv_sqrt(block)
        tangent = scale * core.sample_standard_symmetric(block.shape[0], rng)
        result[e] = core.sym(root @ core.sym_expm(tangent) @ root)
    return result


def pilot_step_size(posterior, cfg: ExperimentBConfig, name: str) -> Tuple[float, Array, List[Dict[str, object]]]:
    current = cfg.initial_step(posterior.n)
    attempts: List[Dict[str, object]] = []
    best_center: Optional[Array] = None
    best_score = float("inf")
    best_h = current

    for attempt in range(cfg.pilot_max_attempts):
        chain_results = []
        for chain in range(2):
            rng = np.random.default_rng(stable_name_seed(name, cfg.seed) + 1000 * attempt + chain)
            w_init = identity_airm_jitter(posterior.e_count, posterior.d, rng, scale=0.08)
            result = core.run_conemala_chain(
                posterior=posterior,
                w_init=w_init,
                burn_in=cfg.pilot_burn,
                retained=cfg.pilot_retained,
                thin=1,
                step_size=current,
                seed=stable_name_seed(name, cfg.seed) + 10_000 * attempt + chain,
            )
            chain_results.append(result)

        acceptance = np.asarray([r.acceptance for r in chain_results], dtype=float)
        failures = np.asarray([r.numerical_failure_rate for r in chain_results], dtype=float)
        pooled = np.concatenate([r.samples for r in chain_results], axis=0)
        center = np.mean(pooled, axis=0)
        score = abs(float(np.mean(acceptance)) - 0.62)
        if np.max(failures) > 0.0:
            score += 10.0
        if np.min(acceptance) < 0.10:
            score += 5.0
        attempts.append(
            {
                "attempt": attempt + 1,
                "step_size": current,
                "acceptance": acceptance.tolist(),
                "mean_acceptance": float(np.mean(acceptance)),
                "maximum_failure_rate": float(np.max(failures)),
            }
        )
        print(
            f"  pilot {attempt+1}: h={current:.7g}, "
            f"acceptance={np.round(acceptance, 3).tolist()}, "
            f"fail={np.max(failures):.4f}"
        )
        if score < best_score:
            best_score = score
            best_h = current
            best_center = center

        mean_acc = float(np.mean(acceptance))
        if np.max(failures) == 0.0 and 0.40 <= mean_acc <= 0.82 and np.min(acceptance) >= 0.20:
            break
        if np.max(failures) > 0.0 or mean_acc < 0.40:
            current *= 0.60
        else:
            current *= 1.45
        current = float(np.clip(current, 2e-5, 2e-2))

    assert best_center is not None
    return float(best_h), best_center, attempts


def diagnostic_gate(diag_df: pd.DataFrame, chain_results: Sequence[object], cfg: ExperimentBConfig) -> Tuple[bool, Dict[str, float]]:
    max_rhat = float(diag_df["rank_split_rhat"].max())
    min_ess = float(diag_df["ess"].min())
    min_acc = float(min(r.acceptance for r in chain_results))
    max_acc = float(max(r.acceptance for r in chain_results))
    max_failure = float(max(r.numerical_failure_rate for r in chain_results))
    passed = bool(
        max_rhat <= cfg.rhat_threshold
        and min_ess >= cfg.min_ess_threshold
        and max_failure == 0.0
        and min_acc >= 0.10
        and max_acc <= 0.98
    )
    return passed, {
        "max_rank_split_rhat": max_rhat,
        "min_ess": min_ess,
        "min_acceptance": min_acc,
        "max_acceptance": max_acc,
        "mean_acceptance": float(np.mean([r.acceptance for r in chain_results])),
        "max_numerical_failure_rate": max_failure,
    }


def bundle_paths(output_dir: Path, name: str) -> Dict[str, Path]:
    directory = output_dir / "contexts" / name
    return {
        "dir": directory,
        "meta": directory / "fit_metadata.json",
        "samples": directory / "posterior_draw_subset.npz",
        "diagnostics": directory / "sampler_diagnostics.csv",
    }


def load_existing_bundle(output_dir: Path, context: ContextSpec, cfg: ExperimentBConfig) -> Optional[PosteriorBundle]:
    paths = bundle_paths(output_dir, context.name)
    if cfg.force or not all(paths[key].exists() for key in ("meta", "samples", "diagnostics")):
        return None
    try:
        meta = json.load(open(paths["meta"], "r", encoding="utf-8"))
        selected = np.asarray(context.data[context.indices], dtype=float)
        data_hash = hash_array(selected)
        scientific = {
            "profile": cfg.profile,
            "rho": cfg.rho,
            "nu": cfg.nu,
            "psi_scale": cfg.psi_scale,
            "n_chains": cfg.n_chains,
            "burn_in": cfg.burn_in,
            "retained": cfg.retained,
            "thin": cfg.thin,
            "data_hash": data_hash,
            "n_fields": int(len(context.indices)),
        }
        if any(meta.get(key) != value for key, value in scientific.items()):
            return None
        saved = np.load(paths["samples"])
        diagnostics = meta["diagnostics"]
        return PosteriorBundle(
            name=context.name,
            weights=np.asarray(saved["weights"], dtype=float),
            mean_weight=np.asarray(saved["mean_weight"], dtype=float),
            mean_precision=np.asarray(saved["mean_precision"], dtype=float),
            diagnostics=diagnostics,
            n_fields=int(meta["n_fields"]),
            selected_step=float(meta["selected_step"]),
            data_hash=data_hash,
        )
    except Exception:
        return None


def fit_context(context: ContextSpec, dataset: MeteostatDataset, cfg: ExperimentBConfig, output_dir: Path) -> PosteriorBundle:
    existing = load_existing_bundle(output_dir, context, cfg)
    if existing is not None:
        print(f"\n[resume] {context.name}: using compatible saved posterior subset")
        return existing

    selected = np.asarray(context.data[context.indices], dtype=float)
    if len(selected) < cfg.minimum_posterior_fields and cfg.profile != "smoke":
        raise RuntimeError(
            f"Context {context.name} has only {len(selected)} fields; "
            f"minimum is {cfg.minimum_posterior_fields}."
        )
    y_flat = selected.reshape(len(selected), -1)
    posterior = core.GeneModulePosterior(
        y=y_flat,
        edges=dataset.edges,
        m=len(dataset.station_ids),
        d=len(dataset.variable_names),
        rho=cfg.rho,
        nu=cfg.nu,
        psi=cfg.psi,
    )

    print("\n" + "=" * 84)
    print(f"Context: {context.name} | n={posterior.n}")
    print("=" * 84)
    selected_step, warm_center, pilot_attempts = pilot_step_size(posterior, cfg, context.name)
    print(f"Selected fixed production h={selected_step:.7g}")

    chain_results = []
    for chain in range(cfg.n_chains):
        rng = np.random.default_rng(stable_name_seed(context.name, cfg.seed) + 50_000 + chain)
        w_init = jitter_around(warm_center, rng, scale=0.07 + 0.01 * chain)
        result = core.run_conemala_chain(
            posterior=posterior,
            w_init=w_init,
            burn_in=cfg.burn_in,
            retained=cfg.retained,
            thin=cfg.thin,
            step_size=selected_step,
            seed=stable_name_seed(context.name, cfg.seed) + 100_000 + chain,
        )
        chain_results.append(result)
        print(
            f"  chain {chain+1}/{cfg.n_chains}: "
            f"burn_acc={result.burn_acceptance:.3f}, "
            f"prod_acc={result.acceptance:.3f}, "
            f"fail={result.numerical_failure_rate:.4f}, "
            f"runtime={result.runtime_sec:.1f}s"
        )

    samples_by_chain = np.stack([r.samples for r in chain_results], axis=0)
    pooled = samples_by_chain.reshape(-1, posterior.e_count, posterior.d, posterior.d)
    diag_df = core.summarize_diagnostics(posterior, samples_by_chain, chain_results)
    passed, gate = diagnostic_gate(diag_df, chain_results, cfg)
    if cfg.profile != "smoke" and not passed:
        print(
            f"  [diagnostic warning] {context.name} did not pass the "
            f"scientific gate: {gate}. The fit will be saved for diagnosis "
            "but EXCLUDED from all cross-context scientific comparisons."
        )

    mean_weight = np.mean(pooled, axis=0)
    mean_precision = posterior.assemble_q(mean_weight)
    keep = capped_indices(len(pooled), cfg.saved_draw_cap, stable_name_seed(context.name, cfg.seed) + 7)
    saved_weights = pooled[keep]

    paths = bundle_paths(output_dir, context.name)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    diag_df.to_csv(paths["diagnostics"], index=False)
    np.savez_compressed(
        paths["samples"],
        weights=saved_weights,
        mean_weight=mean_weight,
        mean_precision=mean_precision,
    )
    diagnostics = {
        **gate,
        "passed": bool(passed),
        "production_acceptance_by_chain": [float(r.acceptance) for r in chain_results],
        "burn_acceptance_by_chain": [float(r.burn_acceptance) for r in chain_results],
        "runtime_sec_by_chain": [float(r.runtime_sec) for r in chain_results],
        "pilot_attempts": pilot_attempts,
    }
    data_hash = hash_array(selected)
    meta = {
        "profile": cfg.profile,
        "context": context.name,
        "scope": context.scope,
        "interpretation": context.interpretation,
        "n_fields": int(len(context.indices)),
        "data_hash": data_hash,
        "rho": cfg.rho,
        "nu": cfg.nu,
        "psi_scale": cfg.psi_scale,
        "n_chains": cfg.n_chains,
        "burn_in": cfg.burn_in,
        "retained": cfg.retained,
        "thin": cfg.thin,
        "selected_step": selected_step,
        "saved_draws": int(len(saved_weights)),
        "diagnostics": diagnostics,
    }
    write_json(paths["meta"], meta)

    return PosteriorBundle(
        name=context.name,
        weights=saved_weights,
        mean_weight=mean_weight,
        mean_precision=mean_precision,
        diagnostics=diagnostics,
        n_fields=int(len(context.indices)),
        selected_step=selected_step,
        data_hash=data_hash,
    )


# =============================================================================
# Geometry summaries
# =============================================================================


def airm_distance(a: Array, b: Array) -> float:
    return core.airm_distance(core.sym(a), core.sym(b))


def geometry_pair_rows(bundles: Mapping[str, PosteriorBundle]) -> List[Dict[str, object]]:
    names = sorted(bundles)
    rows = []
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            wa = bundles[first].mean_weight
            wb = bundles[second].mean_weight
            distances = np.asarray([airm_distance(a, b) for a, b in zip(wa, wb)])
            qa = bundles[first].mean_precision
            qb = bundles[second].mean_precision
            rows.append(
                {
                    "geometry_a": first,
                    "geometry_b": second,
                    "mean_edge_affine_invariant_distance": float(np.mean(distances)),
                    "median_edge_affine_invariant_distance": float(np.median(distances)),
                    "maximum_edge_affine_invariant_distance": float(np.max(distances)),
                    "precision_relative_frobenius_change": float(
                        np.linalg.norm(qa - qb) / max(np.linalg.norm(qa), 1e-12)
                    ),
                }
            )
    return rows


def geometry_edge_rows(bundles: Mapping[str, PosteriorBundle], dataset: MeteostatDataset) -> List[Dict[str, object]]:
    rows = []
    for name, bundle in bundles.items():
        for e, ((i, j), w) in enumerate(zip(dataset.edges, bundle.mean_weight)):
            trace = float(np.trace(w))
            normalized = w.shape[0] * w / max(trace, 1e-12)
            off = w - np.diag(np.diag(w))
            rows.append(
                {
                    "geometry": name,
                    "edge_index": e,
                    "station_i": dataset.station_ids[i],
                    "station_j": dataset.station_ids[j],
                    "trace": trace,
                    "shape_distance_from_identity": float(np.linalg.norm(normalized - np.eye(w.shape[0]))),
                    "relative_offdiagonal_strength": float(np.linalg.norm(off) / max(np.linalg.norm(w), 1e-12)),
                    "minimum_eigenvalue": float(np.min(np.linalg.eigvalsh(core.sym(w)))),
                    "condition_number": float(np.linalg.cond(w)),
                }
            )
    return rows


def selected_comparison_pairs(bundles: Mapping[str, PosteriorBundle]) -> List[Tuple[str, str, str]]:
    names = set(bundles)
    pairs: List[Tuple[str, str, str]] = []
    for a, b, family in (
        ("global_train_raw", "global_train_anomaly", "view"),
        ("global_train_anomaly", "global_train_innovation", "view"),
        ("global_train_raw", "global_train_innovation", "view"),
    ):
        if {a, b}.issubset(names):
            pairs.append((a, b, family))

    regime = sorted(n for n in names if n.startswith("train_weather_regime_") and n.endswith("_anomaly"))
    season = sorted(n for n in names if n.startswith("descriptive_") and n.endswith("_anomaly"))
    for a, b in itertools.combinations(regime, 2):
        pairs.append((a, b, "regime"))
    for a, b in itertools.combinations(season, 2):
        pairs.append((a, b, "season"))
    return pairs


def posterior_edge_reconfiguration_rows(
    bundles: Mapping[str, PosteriorBundle],
    dataset: MeteostatDataset,
    cfg: ExperimentBConfig,
) -> List[Dict[str, object]]:
    rows = []
    for pair_index, (name_a, name_b, family) in enumerate(selected_comparison_pairs(bundles)):
        a = bundles[name_a]
        b = bundles[name_b]
        count = min(len(a.weights), len(b.weights), cfg.comparison_draws)
        rng = np.random.default_rng(cfg.seed + 20_003 * pair_index)
        ia = rng.choice(len(a.weights), count, replace=False)
        ib = rng.choice(len(b.weights), count, replace=False)

        for e, (node_i, node_j) in enumerate(dataset.edges):
            distances = np.asarray(
                [airm_distance(a.weights[x, e], b.weights[y, e]) for x, y in zip(ia, ib)],
                dtype=float,
            )
            trace_a = np.trace(a.weights[ia, e], axis1=1, axis2=2)
            trace_b = np.trace(b.weights[ib, e], axis1=1, axis2=2)
            log_trace_ratio = np.log(np.maximum(trace_b, 1e-12) / np.maximum(trace_a, 1e-12))
            row = {
                "comparison_family": family,
                "geometry_a": name_a,
                "geometry_b": name_b,
                "edge_index": e,
                "station_i": dataset.station_ids[node_i],
                "station_j": dataset.station_ids[node_j],
                "station_name_i": dataset.station_names[node_i],
                "station_name_j": dataset.station_names[node_j],
                "posterior_draw_pairs": int(count),
                "distance_between_posterior_mean_blocks": airm_distance(a.mean_weight[e], b.mean_weight[e]),
                "distance_mean": float(np.mean(distances)),
                "distance_q05": float(np.quantile(distances, 0.05)),
                "distance_q50": float(np.quantile(distances, 0.50)),
                "distance_q95": float(np.quantile(distances, 0.95)),
                "log_trace_ratio_mean": float(np.mean(log_trace_ratio)),
                "probability_geometry_b_trace_stronger": float(np.mean(log_trace_ratio > 0.0)),
            }
            for delta in cfg.practical_deltas:
                row[f"probability_distance_above_{delta:g}"] = float(np.mean(distances > delta))
            rows.append(row)
    return rows


def context_comparison_summary(edge_table: pd.DataFrame) -> pd.DataFrame:
    if edge_table.empty:
        return pd.DataFrame()
    probability_columns = [c for c in edge_table.columns if c.startswith("probability_distance_above_")]
    aggregations = {
        "distance_mean": ["mean", "median", "max"],
        "distance_between_posterior_mean_blocks": ["mean", "median", "max"],
    }
    for column in probability_columns:
        aggregations[column] = ["mean", "min", "max"]
    grouped = edge_table.groupby(["comparison_family", "geometry_a", "geometry_b"]).agg(aggregations)
    grouped.columns = ["_".join(parts) for parts in grouped.columns]
    return grouped.reset_index()


# =============================================================================
# Directional generalized deformation spectrum
# =============================================================================


def generalized_modes(a: Array, b: Array) -> Tuple[Array, Array]:
    # scipy.linalg.eigh solves b v = lambda a v when called eigh(b, a).
    eigenvalues, eigenvectors = generalized_eigh(core.sym(b), core.sym(a), check_finite=False)
    order = np.argsort(np.log(eigenvalues))[::-1]
    return np.log(eigenvalues[order]), eigenvectors[:, order]


def mode_alignment_matrix(reference_vectors: Array, candidate_vectors: Array, metric: Array) -> Array:
    # Both generalized eigensystems are normalized in their own A-metrics.
    # For stable labeling, compare candidate directions to reference directions
    # in the reference mean-A metric and use absolute alignment.
    return np.abs(reference_vectors.T @ core.sym(metric) @ candidate_vectors)


def match_modes(reference_vectors: Array, eta: Array, vectors: Array, reference_metric: Array) -> Tuple[Array, Array]:
    alignment = mode_alignment_matrix(reference_vectors, vectors, reference_metric)
    rows, cols = linear_sum_assignment(-alignment)
    permutation = np.empty(len(rows), dtype=int)
    permutation[rows] = cols
    eta_ordered = eta[permutation]
    vectors_ordered = vectors[:, permutation].copy()
    for k in range(vectors_ordered.shape[1]):
        sign = float(reference_vectors[:, k].T @ reference_metric @ vectors_ordered[:, k])
        if sign < 0.0:
            vectors_ordered[:, k] *= -1.0
    return eta_ordered, vectors_ordered


def directional_deformation_rows(
    bundles: Mapping[str, PosteriorBundle],
    dataset: MeteostatDataset,
    cfg: ExperimentBConfig,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    d = len(dataset.variable_names)

    for pair_index, (name_a, name_b, family) in enumerate(selected_comparison_pairs(bundles)):
        a = bundles[name_a]
        b = bundles[name_b]
        count = min(len(a.weights), len(b.weights), cfg.comparison_draws)
        rng = np.random.default_rng(cfg.seed + 31_001 * pair_index)
        ia = rng.choice(len(a.weights), count, replace=False)
        ib = rng.choice(len(b.weights), count, replace=False)

        for e, (node_i, node_j) in enumerate(dataset.edges):
            mean_eta, mean_vectors = generalized_modes(a.mean_weight[e], b.mean_weight[e])
            eta_draws = np.empty((count, d), dtype=float)
            vector_draws = np.empty((count, d, d), dtype=float)
            reference_metric = core.sym(a.mean_weight[e])
            for s, (x, y) in enumerate(zip(ia, ib)):
                eta, vectors = generalized_modes(a.weights[x, e], b.weights[y, e])
                eta, vectors = match_modes(mean_vectors, eta, vectors, reference_metric)
                eta_draws[s] = eta
                vector_draws[s] = vectors

            for mode in range(d):
                values = eta_draws[:, mode]
                dominant = np.argmax(np.abs(vector_draws[:, :, mode]), axis=1)
                row: Dict[str, object] = {
                    "comparison_family": family,
                    "geometry_a": name_a,
                    "geometry_b": name_b,
                    "edge_index": e,
                    "station_i": dataset.station_ids[node_i],
                    "station_j": dataset.station_ids[node_j],
                    "mode_rank": mode + 1,
                    "mean_block_eta": float(mean_eta[mode]),
                    "eta_mean": float(np.mean(values)),
                    "eta_q05": float(np.quantile(values, 0.05)),
                    "eta_q50": float(np.quantile(values, 0.50)),
                    "eta_q95": float(np.quantile(values, 0.95)),
                    "probability_strengthening": float(np.mean(values > 0.0)),
                    "probability_weakening": float(np.mean(values < 0.0)),
                    "mean_mode_dominant_variable": dataset.variable_names[int(np.argmax(np.abs(mean_vectors[:, mode])))],
                }
                for v, variable in enumerate(dataset.variable_names):
                    row[f"mean_direction_loading_{variable}"] = float(mean_vectors[v, mode])
                    row[f"probability_{variable}_dominant"] = float(np.mean(dominant == v))
                rows.append(row)
    return rows


# =============================================================================
# Within-context eigenmodes, partial correlations and conditional uncertainty
# =============================================================================


def posterior_edge_mode_rows(bundles: Mapping[str, PosteriorBundle], dataset: MeteostatDataset, cfg: ExperimentBConfig) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    d = len(dataset.variable_names)
    for bundle_index, (name, bundle) in enumerate(bundles.items()):
        draw_idx = capped_indices(len(bundle.weights), cfg.structural_draw_cap, cfg.seed + 40_001 + bundle_index)
        sampled = bundle.weights[draw_idx]
        for e, (node_i, node_j) in enumerate(dataset.edges):
            values_mean, vectors_mean = np.linalg.eigh(core.sym(bundle.mean_weight[e]))
            order = np.argsort(values_mean)[::-1]
            values_mean = values_mean[order]
            vectors_mean = vectors_mean[:, order]
            draw_values = np.empty((len(draw_idx), d), dtype=float)
            draw_vectors = np.empty((len(draw_idx), d, d), dtype=float)
            for s, block in enumerate(sampled[:, e]):
                values, vectors = np.linalg.eigh(core.sym(block))
                order_draw = np.argsort(values)[::-1]
                values = values[order_draw]
                vectors = vectors[:, order_draw]
                alignment = np.abs(vectors_mean.T @ vectors)
                rr, cc = linear_sum_assignment(-alignment)
                permutation = np.empty(d, dtype=int)
                permutation[rr] = cc
                values = values[permutation]
                vectors = vectors[:, permutation]
                for k in range(d):
                    if np.dot(vectors[:, k], vectors_mean[:, k]) < 0:
                        vectors[:, k] *= -1
                draw_values[s] = values
                draw_vectors[s] = vectors
            shares = draw_values / np.maximum(np.sum(draw_values, axis=1, keepdims=True), 1e-12)
            for mode in range(d):
                dominant = np.argmax(np.abs(draw_vectors[:, :, mode]), axis=1)
                row: Dict[str, object] = {
                    "geometry": name,
                    "edge_index": e,
                    "station_i": dataset.station_ids[node_i],
                    "station_j": dataset.station_ids[node_j],
                    "mode_rank": mode + 1,
                    "eigenvalue_mean": float(np.mean(draw_values[:, mode])),
                    "eigenvalue_q05": float(np.quantile(draw_values[:, mode], 0.05)),
                    "eigenvalue_q95": float(np.quantile(draw_values[:, mode], 0.95)),
                    "eigenvalue_share_mean": float(np.mean(shares[:, mode])),
                    "mean_block_eigenvalue": float(values_mean[mode]),
                    "dominant_variable_mean_block": dataset.variable_names[int(np.argmax(np.abs(vectors_mean[:, mode])))],
                }
                for v, variable in enumerate(dataset.variable_names):
                    row[f"loading_{variable}_mean"] = float(np.mean(draw_vectors[:, v, mode]))
                    row[f"probability_{variable}_dominant"] = float(np.mean(dominant == v))
                rows.append(row)
    return rows


def precision_bank(bundle: PosteriorBundle, dataset: MeteostatDataset, rho: float, draw_indices: Array) -> Array:
    ops = core.make_edge_operators(dataset.edges, len(dataset.station_ids), len(dataset.variable_names))
    return np.asarray([core.precision_from_weights(bundle.weights[i], ops, rho) for i in draw_indices], dtype=float)


def coordinate_metadata(dataset: MeteostatDataset) -> List[Dict[str, object]]:
    rows = []
    d = len(dataset.variable_names)
    for station_index, (station_id, station_name) in enumerate(zip(dataset.station_ids, dataset.station_names)):
        for variable_index, variable in enumerate(dataset.variable_names):
            rows.append(
                {
                    "coordinate": station_index * d + variable_index,
                    "station_index": station_index,
                    "station_id": station_id,
                    "station_name": station_name,
                    "variable_index": variable_index,
                    "variable": variable,
                }
            )
    return rows


def strongest_partial_correlations(bundles: Mapping[str, PosteriorBundle], dataset: MeteostatDataset, cfg: ExperimentBConfig) -> pd.DataFrame:
    metadata = coordinate_metadata(dataset)
    rows = []
    primary = [name for name in ("global_train_raw", "global_train_anomaly", "global_train_innovation") if name in bundles]
    for bundle_index, name in enumerate(primary):
        bundle = bundles[name]
        idx = capped_indices(len(bundle.weights), cfg.structural_draw_cap, cfg.seed + 50_003 + bundle_index)
        q = precision_bank(bundle, dataset, cfg.rho, idx)
        diag = np.diagonal(q, axis1=1, axis2=2)
        scale = np.sqrt(np.maximum(diag[:, :, None] * diag[:, None, :], 1e-20))
        partial = -q / scale
        for s in range(len(partial)):
            np.fill_diagonal(partial[s], 1.0)
        n_dim = partial.shape[1]
        for i in range(n_dim):
            for j in range(i + 1, n_dim):
                values = partial[:, i, j]
                rows.append(
                    {
                        "geometry": name,
                        "coordinate_a": i,
                        "coordinate_b": j,
                        "station_a": metadata[i]["station_id"],
                        "station_b": metadata[j]["station_id"],
                        "station_name_a": metadata[i]["station_name"],
                        "station_name_b": metadata[j]["station_name"],
                        "variable_a": metadata[i]["variable"],
                        "variable_b": metadata[j]["variable"],
                        "same_station": bool(metadata[i]["station_index"] == metadata[j]["station_index"]),
                        "posterior_mean": float(np.mean(values)),
                        "posterior_q05": float(np.quantile(values, 0.05)),
                        "posterior_q50": float(np.quantile(values, 0.50)),
                        "posterior_q95": float(np.quantile(values, 0.95)),
                        "probability_positive": float(np.mean(values > 0.0)),
                        "probability_negative": float(np.mean(values < 0.0)),
                        "probability_abs_above_0_2": float(np.mean(np.abs(values) > 0.2)),
                        "absolute_posterior_mean": float(abs(np.mean(values))),
                    }
                )
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    return (
        table.sort_values(["geometry", "absolute_posterior_mean"], ascending=[True, False])
        .groupby("geometry", as_index=False, group_keys=False)
        .head(40)
        .reset_index(drop=True)
    )


def station_conditional_uncertainty_rows(bundles: Mapping[str, PosteriorBundle], dataset: MeteostatDataset, cfg: ExperimentBConfig) -> List[Dict[str, object]]:
    rows = []
    d = len(dataset.variable_names)
    primary = [name for name in ("global_train_raw", "global_train_anomaly", "global_train_innovation") if name in bundles]
    for bundle_index, name in enumerate(primary):
        bundle = bundles[name]
        idx = capped_indices(len(bundle.weights), cfg.structural_draw_cap, cfg.seed + 60_007 + bundle_index)
        q = precision_bank(bundle, dataset, cfg.rho, idx)
        for station in range(len(dataset.station_ids)):
            sl = slice(station * d, (station + 1) * d)
            blocks = np.asarray([np.linalg.inv(core.sym(matrix[sl, sl])) for matrix in q])
            trace = np.trace(blocks, axis1=1, axis2=2)
            row: Dict[str, object] = {
                "geometry": name,
                "station_index": station,
                "station_id": dataset.station_ids[station],
                "station_name": dataset.station_names[station],
                "conditional_variance_trace_mean": float(np.mean(trace)),
                "conditional_variance_trace_q05": float(np.quantile(trace, 0.05)),
                "conditional_variance_trace_q95": float(np.quantile(trace, 0.95)),
            }
            for v, variable in enumerate(dataset.variable_names):
                values = blocks[:, v, v]
                row[f"{variable}_conditional_variance_mean"] = float(np.mean(values))
                row[f"{variable}_conditional_variance_q05"] = float(np.quantile(values, 0.05))
                row[f"{variable}_conditional_variance_q95"] = float(np.quantile(values, 0.95))
            rows.append(row)
    return rows


def variable_specific_effective_resistance_rows(bundles: Mapping[str, PosteriorBundle], dataset: MeteostatDataset, cfg: ExperimentBConfig) -> List[Dict[str, object]]:
    # This is the Gaussian covariance-derived coordinate contrast variance used
    # in the earlier weather analysis; it is a secondary descriptive summary.
    rows = []
    d = len(dataset.variable_names)
    geographic = haversine_distance_matrix(dataset.coordinates)
    primary = [name for name in ("global_train_anomaly", "global_train_innovation") if name in bundles]
    for bundle_index, name in enumerate(primary):
        bundle = bundles[name]
        idx = capped_indices(len(bundle.weights), cfg.structural_draw_cap, cfg.seed + 70_009 + bundle_index)
        q = precision_bank(bundle, dataset, cfg.rho, idx)
        covariance = np.asarray([np.linalg.inv(core.sym(matrix)) for matrix in q])
        for i in range(len(dataset.station_ids)):
            for j in range(i + 1, len(dataset.station_ids)):
                for v, variable in enumerate(dataset.variable_names):
                    ci = i * d + v
                    cj = j * d + v
                    values = covariance[:, ci, ci] + covariance[:, cj, cj] - 2.0 * covariance[:, ci, cj]
                    rows.append(
                        {
                            "geometry": name,
                            "station_i": dataset.station_ids[i],
                            "station_j": dataset.station_ids[j],
                            "station_name_i": dataset.station_names[i],
                            "station_name_j": dataset.station_names[j],
                            "variable": variable,
                            "geographic_distance_km": float(geographic[i, j]),
                            "effective_resistance_mean": float(np.mean(values)),
                            "effective_resistance_q05": float(np.quantile(values, 0.05)),
                            "effective_resistance_q50": float(np.quantile(values, 0.50)),
                            "effective_resistance_q95": float(np.quantile(values, 0.95)),
                        }
                    )
    return rows


# =============================================================================
# Main experiment
# =============================================================================


def run_experiment(cfg: ExperimentBConfig) -> Dict[str, object]:
    output_dir = REPO_ROOT / cfg.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(cfg.csv_path)
    if not csv_path.is_absolute():
        csv_path = REPO_ROOT / csv_path
    cache_dir = REPO_ROOT / "data" / "cache" / "meteostat"
    ensure_one_year_csv(csv_path, cache_dir, cfg.start_date, cfg.end_date)
    dataset = load_and_prepare_meteostat(csv_path, cfg)

    print("\nPrepared Meteostat dataset")
    print("---------------------------")
    print(f"time points: {len(dataset.times)}")
    print(f"stations: {len(dataset.station_ids)}")
    print(f"variables: {len(dataset.variable_names)}")
    print(f"field dimension: {len(dataset.station_ids) * len(dataset.variable_names)}")
    print(f"graph edges: {len(dataset.edges)}")
    for e, ((i, j), km) in enumerate(zip(dataset.edges, dataset.edge_distances_km)):
        print(f"  {e:2d}: {dataset.station_ids[i]}--{dataset.station_ids[j]} ({km:.1f} km)")

    if len(dataset.edges) != 16:
        warnings.warn(f"Expected 16 edges for the fixed station set; found {len(dataset.edges)}")

    transform = MeteostatSupportTransform()
    y_transformed = transform.forward(dataset.y_physical)
    train_end, cal_end = chronological_split_indices(len(y_transformed), cfg)
    standardizer = FieldStandardizer.fit(y_transformed[:train_end])
    y_raw = standardizer.transform(y_transformed)

    climatology = DiurnalClimatology.fit(y_raw[:train_end], dataset.times[:train_end])
    y_anomaly = climatology.transform(y_raw, dataset.times)

    k_tau = cfg.innovation_hours // cfg.sampling_hours
    train_pairs = build_forecast_pairs(
        y_raw,
        dataset.times,
        0,
        train_end,
        cfg.history_length,
        k_tau,
        cfg.sampling_hours,
    )
    calibration_pairs = build_forecast_pairs(
        y_raw,
        dataset.times,
        train_end,
        cal_end,
        cfg.history_length,
        k_tau,
        cfg.sampling_hours,
    )
    test_pairs = build_forecast_pairs(
        y_raw,
        dataset.times,
        cal_end,
        len(y_raw),
        cfg.history_length,
        k_tau,
        cfg.sampling_hours,
    )
    innovation_fields = train_pairs.residuals.reshape(-1, len(dataset.station_ids), len(dataset.variable_names))

    raw_features = build_raw_regime_features(y_raw, dataset.times, cfg.sampling_hours)
    anomaly_features, anomaly_feature_names = build_anomaly_regime_features(
        y_anomaly,
        dataset.times,
        cfg.sampling_hours,
        cfg.regime_tendency_hours,
        cfg.regime_smoothing_hours,
    )
    raw_kmeans = fit_kmeans_regimes(raw_features[:train_end], cfg.n_regimes, cfg.seed + 10)
    anomaly_kmeans = fit_kmeans_regimes(anomaly_features[:train_end], cfg.n_regimes, cfg.seed + 11)
    raw_regimes = raw_kmeans.transform(raw_features)
    anomaly_regimes = anomaly_kmeans.transform(anomaly_features)
    seasons = season_labels(dataset.times)

    hours_train = dataset.times[:train_end].hour.to_numpy()
    raw_v = cramers_v(hours_train, raw_regimes[:train_end])
    anomaly_v = cramers_v(hours_train, anomaly_regimes[:train_end])
    observed_hours = np.where(climatology.count_by_hour > 0)[0]
    max_hour_anomaly = 0.0
    for hour in observed_hours:
        idx = np.where(dataset.times[:train_end].hour.to_numpy() == hour)[0]
        if len(idx):
            max_hour_anomaly = max(max_hour_anomaly, float(np.max(np.abs(np.mean(y_anomaly[idx], axis=0)))))

    regime_label_names = np.asarray([regime_names(cfg.n_regimes)[i] for i in anomaly_regimes], dtype=object)
    partition = np.where(
        np.arange(len(dataset.times)) < train_end,
        "train",
        np.where(np.arange(len(dataset.times)) < cal_end, "calibration", "test"),
    )
    pd.DataFrame(
        {
            "time": dataset.times,
            "partition": partition,
            "season": seasons,
            "regime": regime_label_names,
            "raw_regime_index": raw_regimes,
            "anomaly_regime_index": anomaly_regimes,
        }
    ).to_csv(output_dir / "time_regime_season_labels.csv", index=False)

    ordered_centers = anomaly_kmeans.centers[anomaly_kmeans.label_order]
    pd.DataFrame(ordered_centers, columns=anomaly_feature_names).to_csv(
        output_dir / "regime_centers_standardized.csv", index_label="regime_index"
    )
    np.savez_compressed(
        output_dir / "preprocessing_reference.npz",
        standardizer_mean=standardizer.mean,
        standardizer_std=standardizer.std,
        diurnal_mean_by_hour=climatology.mean_by_hour,
        diurnal_count_by_hour=climatology.count_by_hour,
        coordinates=dataset.coordinates,
        edges=np.asarray(dataset.edges, dtype=int),
    )
    write_json(
        output_dir / "dediurnalization_diagnostic_summary.json",
        {
            "maximum_absolute_training_hour_anomaly_mean": max_hour_anomaly,
            "raw_feature_regime_hour_training_cramers_v": raw_v,
            "anomaly_regime_hour_training_cramers_v": anomaly_v,
            "cramers_v_reduction_raw_minus_anomaly": raw_v - anomaly_v,
            "tendency_hours": cfg.regime_tendency_hours,
            "smoothing_hours": cfg.regime_smoothing_hours,
            "climatology_fit_scope": "training observations only",
        },
    )

    contexts = build_contexts(
        y_raw,
        y_anomaly,
        innovation_fields,
        train_end,
        anomaly_regimes,
        seasons,
        cfg,
    )
    manifest_rows = []
    for context in contexts:
        manifest_rows.append(
            {
                "context": context.name,
                "n_fields": len(context.indices),
                "scope": context.scope,
                "interpretation": context.interpretation,
            }
        )
    pd.DataFrame(manifest_rows).to_csv(output_dir / "context_manifest.csv", index=False)

    # ---------------------------------------------------------------------
    # Fit every requested context.  Pilot/paper runs do NOT abort when one
    # context misses the diagnostic gate.  Every completed fit is saved,
    # diagnostics are written incrementally, and only diagnostically valid
    # bundles are admitted to downstream scientific comparisons.
    #
    # This separation is essential:
    #
    #   attempted context
    #       -> saved posterior + diagnostics
    #       -> pass: valid_bundles
    #       -> fail: failed_contexts.csv, excluded from comparisons
    #
    # Unexpected context-specific exceptions are also recorded and the
    # remaining contexts are still attempted.
    # ---------------------------------------------------------------------
    all_bundles: Dict[str, PosteriorBundle] = {}
    valid_bundles: Dict[str, PosteriorBundle] = {}
    diagnostics_rows: List[Dict[str, object]] = []
    failure_rows: List[Dict[str, object]] = []

    diagnostics_path = output_dir / "condition_diagnostics.csv"
    failures_path = output_dir / "failed_contexts.csv"

    for context_index, context in enumerate(contexts, start=1):
        print(
            f"\n[context {context_index}/{len(contexts)}] "
            f"{context.name}"
        )

        try:
            bundle = fit_context(context, dataset, cfg, output_dir)
            all_bundles[context.name] = bundle

            passed = bool(bundle.diagnostics.get("passed", False))
            row = {
                "context": context.name,
                "n_fields": bundle.n_fields,
                "scope": context.scope,
                "interpretation": context.interpretation,
                "selected_step": bundle.selected_step,
                **{
                    k: v
                    for k, v in bundle.diagnostics.items()
                    if k
                    not in {
                        "pilot_attempts",
                        "production_acceptance_by_chain",
                        "burn_acceptance_by_chain",
                        "runtime_sec_by_chain",
                    }
                },
                "acceptance_by_chain": json.dumps(
                    bundle.diagnostics.get(
                        "production_acceptance_by_chain", []
                    )
                ),
                "burn_acceptance_by_chain": json.dumps(
                    bundle.diagnostics.get(
                        "burn_acceptance_by_chain", []
                    )
                ),
                "runtime_sec_by_chain": json.dumps(
                    bundle.diagnostics.get(
                        "runtime_sec_by_chain", []
                    )
                ),
                "fit_status": (
                    "passed"
                    if passed
                    else "diagnostic_gate_failed"
                ),
                "used_in_scientific_comparisons": passed,
                "error": "",
            }
            diagnostics_rows.append(row)

            if passed:
                valid_bundles[context.name] = bundle
                print(
                    f"  [valid] {context.name} will be used in "
                    "cross-context comparisons."
                )
            else:
                failure_rows.append(
                    {
                        "context": context.name,
                        "n_fields": bundle.n_fields,
                        "failure_type": "diagnostic_gate_failed",
                        "selected_step": bundle.selected_step,
                        "max_rank_split_rhat": bundle.diagnostics.get(
                            "max_rank_split_rhat"
                        ),
                        "min_ess": bundle.diagnostics.get("min_ess"),
                        "min_acceptance": bundle.diagnostics.get(
                            "min_acceptance"
                        ),
                        "max_acceptance": bundle.diagnostics.get(
                            "max_acceptance"
                        ),
                        "mean_acceptance": bundle.diagnostics.get(
                            "mean_acceptance"
                        ),
                        "max_numerical_failure_rate": (
                            bundle.diagnostics.get(
                                "max_numerical_failure_rate"
                            )
                        ),
                        "error": "",
                    }
                )
                print(
                    f"  [excluded] {context.name}: diagnostics did not "
                    "meet the prespecified gate."
                )

        except Exception as exc:
            # Context-specific failures should not destroy a long 19-context
            # pilot.  Record the exception and continue.  This is NOT treated
            # as a valid posterior and is never used downstream.
            error_text = f"{type(exc).__name__}: {exc}"
            print(
                f"  [context failure] {context.name}: {error_text}"
            )

            selected = np.asarray(
                context.data[context.indices], dtype=float
            )
            data_hash = hash_array(selected)

            failure_meta = {
                "profile": cfg.profile,
                "context": context.name,
                "scope": context.scope,
                "interpretation": context.interpretation,
                "n_fields": int(len(context.indices)),
                "data_hash": data_hash,
                "fit_status": "exception",
                "used_in_scientific_comparisons": False,
                "error": error_text,
            }
            failure_dir = (
                output_dir / "contexts" / context.name
            )
            failure_dir.mkdir(parents=True, exist_ok=True)
            write_json(
                failure_dir / "fit_failure.json",
                failure_meta,
            )

            diagnostics_rows.append(
                {
                    "context": context.name,
                    "n_fields": int(len(context.indices)),
                    "scope": context.scope,
                    "interpretation": context.interpretation,
                    "selected_step": np.nan,
                    "max_rank_split_rhat": np.nan,
                    "min_ess": np.nan,
                    "min_acceptance": np.nan,
                    "max_acceptance": np.nan,
                    "mean_acceptance": np.nan,
                    "max_numerical_failure_rate": np.nan,
                    "passed": False,
                    "acceptance_by_chain": "[]",
                    "burn_acceptance_by_chain": "[]",
                    "runtime_sec_by_chain": "[]",
                    "fit_status": "exception",
                    "used_in_scientific_comparisons": False,
                    "error": error_text,
                }
            )
            failure_rows.append(
                {
                    "context": context.name,
                    "n_fields": int(len(context.indices)),
                    "failure_type": "exception",
                    "selected_step": np.nan,
                    "max_rank_split_rhat": np.nan,
                    "min_ess": np.nan,
                    "min_acceptance": np.nan,
                    "max_acceptance": np.nan,
                    "mean_acceptance": np.nan,
                    "max_numerical_failure_rate": np.nan,
                    "error": error_text,
                }
            )

        # Write partial status after EVERY context so an interrupted machine/job
        # still leaves a usable diagnostic record.
        pd.DataFrame(diagnostics_rows).to_csv(
            diagnostics_path, index=False
        )
        pd.DataFrame(failure_rows).to_csv(
            failures_path, index=False
        )

    diagnostics_table = pd.DataFrame(diagnostics_rows)
    failure_table = pd.DataFrame(failure_rows)

    # All scientific post-processing is performed ONLY on valid posteriors.
    bundles = valid_bundles

    pairwise = pd.DataFrame(
        geometry_pair_rows(bundles)
    )
    pairwise.to_csv(
        output_dir / "geometry_pairwise_posterior_mean.csv",
        index=False,
    )

    pd.DataFrame(
        geometry_edge_rows(bundles, dataset)
    ).to_csv(
        output_dir / "geometry_edge_summaries.csv",
        index=False,
    )

    edge_change = pd.DataFrame(
        posterior_edge_reconfiguration_rows(
            bundles, dataset, cfg
        )
    )
    edge_change.to_csv(
        output_dir / "posterior_edge_reconfiguration.csv",
        index=False,
    )

    comparison_summary = context_comparison_summary(
        edge_change
    )
    comparison_summary.to_csv(
        output_dir / "context_comparison_summary.csv",
        index=False,
    )

    directional = pd.DataFrame(
        directional_deformation_rows(
            bundles, dataset, cfg
        )
    )
    directional.to_csv(
        output_dir / "directional_deformation_spectrum.csv",
        index=False,
    )

    mode_table = pd.DataFrame(
        posterior_edge_mode_rows(
            bundles, dataset, cfg
        )
    )
    mode_table.to_csv(
        output_dir / "posterior_edge_variable_modes.csv",
        index=False,
    )

    partial = strongest_partial_correlations(
        bundles, dataset, cfg
    )
    partial.to_csv(
        output_dir / "strongest_posterior_partial_correlations.csv",
        index=False,
    )

    pd.DataFrame(
        station_conditional_uncertainty_rows(
            bundles, dataset, cfg
        )
    ).to_csv(
        output_dir / "station_conditional_uncertainty.csv",
        index=False,
    )

    pd.DataFrame(
        variable_specific_effective_resistance_rows(
            bundles, dataset, cfg
        )
    ).to_csv(
        output_dir / "variable_specific_effective_resistance.csv",
        index=False,
    )

    # Compact headline summaries used by the paper.
    def lookup_pair(a: str, b: str) -> Optional[Dict[str, object]]:
        if pairwise.empty:
            return None
        mask = ((pairwise.geometry_a == a) & (pairwise.geometry_b == b)) | ((pairwise.geometry_a == b) & (pairwise.geometry_b == a))
        if not mask.any():
            return None
        return pairwise.loc[mask].iloc[0].to_dict()

    regime_pairs = pairwise[
        pairwise["geometry_a"].str.contains("train_weather_regime_")
        & pairwise["geometry_a"].str.endswith("_anomaly")
        & pairwise["geometry_b"].str.contains("train_weather_regime_")
        & pairwise["geometry_b"].str.endswith("_anomaly")
    ] if not pairwise.empty else pd.DataFrame()
    season_pairs = pairwise[
        pairwise["geometry_a"].str.contains("descriptive_")
        & pairwise["geometry_a"].str.endswith("_anomaly")
        & pairwise["geometry_b"].str.contains("descriptive_")
        & pairwise["geometry_b"].str.endswith("_anomaly")
    ] if not pairwise.empty else pd.DataFrame()

    leading_modes = mode_table[mode_table["mode_rank"] == 1] if not mode_table.empty else pd.DataFrame()
    pressure_summary = {}
    for geometry in ("global_train_anomaly", "global_train_innovation"):
        subset = leading_modes[leading_modes["geometry"] == geometry] if not leading_modes.empty else pd.DataFrame()
        if not subset.empty:
            pressure_summary[geometry] = {
                "mean_leading_eigenvalue_share": float(subset["eigenvalue_share_mean"].mean()),
                "mean_probability_pressure_dominant": float(subset["probability_pressure_dominant"].mean()),
                "edges_with_pressure_as_mean_block_dominant": int(np.sum(subset["dominant_variable_mean_block"] == "pressure")),
                "edge_count": int(len(subset)),
            }

    summary = {
        "experiment": "B_meteostat_posterior_context_geometry",
        "profile": cfg.profile,
        "data": {
            "date_range": [cfg.start_date, cfg.end_date],
            "prepared_time_points": len(dataset.times),
            "stations": len(dataset.station_ids),
            "variables_per_station": len(dataset.variable_names),
            "field_dimension": len(dataset.station_ids) * len(dataset.variable_names),
            "graph_edges": len(dataset.edges),
            "aggregation_hours": cfg.sampling_hours,
            "innovation_hours": cfg.innovation_hours,
            "forecast_pair_counts": {
                "train": len(train_pairs.residuals),
                "calibration": len(calibration_pairs.residuals),
                "test": len(test_pairs.residuals),
            },
        },
        "model": {
            "rho": cfg.rho,
            "wishart_nu": cfg.nu,
            "wishart_psi_scale": cfg.psi_scale,
            "prior_mean": "I_d",
            "sampler": "exact product-AIRM ConeMALA from shared corrected core",
        },
        "diagnostic_gate": {
            "rhat_threshold": cfg.rhat_threshold,
            "min_ess_threshold": cfg.min_ess_threshold,
            "contexts_requested": int(len(contexts)),
            "contexts_completed_with_posterior": int(len(all_bundles)),
            "contexts_passed": int(len(valid_bundles)),
            "contexts_failed_or_excluded": int(len(failure_rows)),
            "scientific_comparisons_use_only_passed_contexts": True,
        },
        "dediurnalization": {
            "max_abs_training_hour_anomaly_mean": max_hour_anomaly,
            "raw_regime_hour_cramers_v": raw_v,
            "anomaly_regime_hour_cramers_v": anomaly_v,
        },
        "headline_pairwise_mean_geometry": {
            "raw_vs_anomaly": lookup_pair("global_train_raw", "global_train_anomaly"),
            "anomaly_vs_innovation": lookup_pair("global_train_anomaly", "global_train_innovation"),
            "raw_vs_innovation": lookup_pair("global_train_raw", "global_train_innovation"),
            "mean_between_regime_anomaly_distance": None if regime_pairs.empty else float(regime_pairs["mean_edge_affine_invariant_distance"].mean()),
            "mean_between_season_anomaly_distance": None if season_pairs.empty else float(season_pairs["mean_edge_affine_invariant_distance"].mean()),
        },
        "leading_mode_pressure_summary": pressure_summary,
        "interpretation": {
            "seasonal": "full-season posteriors are descriptive, not prospective",
            "probabilities": "P(D_e>delta) is a practical effect-size summary for independently fitted continuous posteriors; Experiment A provides known-truth calibration",
            "causality": "Gaussian precision is a working conditional second-order model, not a causal weather model",
        },
    }
    write_json(output_dir / "experiment_summary.json", summary)

    print("\nExperiment B complete")
    print("---------------------")
    print(f"Results: {output_dir.resolve()}")
    print(f"Contexts requested: {len(contexts)}")
    print(
        f"Contexts completed with posterior: "
        f"{len(all_bundles)}/{len(contexts)}"
    )
    print(
        f"Diagnostic gate: {len(valid_bundles)}/{len(contexts)} passed"
    )
    print(
        f"Valid contexts used in scientific comparisons: "
        f"{len(valid_bundles)}"
    )
    if failure_rows:
        print("Excluded/failed contexts:")
        for row in failure_rows:
            if row["failure_type"] == "diagnostic_gate_failed":
                print(
                    "  - "
                    f"{row['context']}: "
                    f"Rhat={row['max_rank_split_rhat']}, "
                    f"ESS={row['min_ess']}, "
                    f"acc=[{row['min_acceptance']}, "
                    f"{row['max_acceptance']}], "
                    f"fail={row['max_numerical_failure_rate']}"
                )
            else:
                print(
                    f"  - {row['context']}: {row['error']}"
                )
    headline = summary["headline_pairwise_mean_geometry"]
    for label in ("raw_vs_anomaly", "anomaly_vs_innovation", "raw_vs_innovation"):
        row = headline[label]
        if row is not None:
            print(f"{label}: mean edge AIRM = {row['mean_edge_affine_invariant_distance']:.3f}")
    if headline["mean_between_regime_anomaly_distance"] is not None:
        print(f"between-regime anomaly mean = {headline['mean_between_regime_anomaly_distance']:.3f}")
    if headline["mean_between_season_anomaly_distance"] is not None:
        print(f"between-season anomaly mean = {headline['mean_between_season_anomaly_distance']:.3f}")
    return summary


# =============================================================================
# CLI
# =============================================================================


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Algorithm 3: Meteostat posterior context geometry")
    parser.add_argument("--profile", choices=("smoke", "pilot", "paper"), default="smoke")
    parser.add_argument(
        "--csv",
        default="data/meteostat/sf_hourly_meteostat_one_year.csv",
        help="Existing long-form Meteostat CSV; downloaded/built if absent.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/experiment_B/meteostat_context_geometry",
    )
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default="2024-01-01")
    parser.add_argument("--sampling-hours", type=int, default=3)
    parser.add_argument("--history", type=int, default=8)
    parser.add_argument("--innovation-hours", type=int, default=12)
    parser.add_argument("--train-fraction", type=float, default=0.60)
    parser.add_argument("--calibration-fraction", type=float, default=0.20)
    parser.add_argument("--knn-k", type=int, default=3)
    parser.add_argument("--n-regimes", type=int, default=4)
    parser.add_argument("--regime-tendency-hours", type=float, default=12.0)
    parser.add_argument("--regime-smoothing-hours", type=float, default=12.0)
    parser.add_argument("--minimum-posterior-fields", type=int, default=120)
    parser.add_argument("--rho", type=float, default=1.0)
    parser.add_argument(
        "--h-at-n200",
        type=float,
        default=8.0e-3,
        help="Initial h reference before target-specific acceptance pilot: h0=REF*200/n.",
    )
    parser.add_argument("--practical-deltas", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    parser.add_argument("--seed", type=int, default=910001)
    parser.add_argument("--force", action="store_true", help="Ignore compatible saved context fits and rerun.")

    # Optional profile overrides.
    parser.add_argument("--n-chains", type=int, default=None)
    parser.add_argument("--burn-in", type=int, default=None)
    parser.add_argument("--retained", type=int, default=None)
    parser.add_argument("--thin", type=int, default=None)
    parser.add_argument("--comparison-draws", type=int, default=None)
    parser.add_argument("--structural-draw-cap", type=int, default=None)
    parser.add_argument("--saved-draw-cap", type=int, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg = make_config(args)
    output_dir = REPO_ROOT / cfg.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "experiment_config.json", asdict(cfg))
    run_experiment(cfg)


if __name__ == "__main__":
    main()
