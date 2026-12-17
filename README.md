# Bayesian Matrix-Weighted Graphs (BMWG)

Code and reproducibility resources accompanying:

**Papri Dey.**  
[Bayesian Matrix-Weighted Graphs for Context-Dependent Multivariate Relationships](https://openreview.net/forum?id=RhBMJ6DiHi).  
International Conference on Learning Representations
(**ICLR 2027**), accepted.

[OpenReview](https://openreview.net/forum?id=RhBMJ6DiHi) |
[arXiv](https://arxiv.org/abs/2609.08055)
Code and processed outputs accompanying


## Overview

Many scientific graphs associate several variables with each node, so a single
scalar edge weight may not adequately describe a multivariate relationship.
This repository implements a **Bayesian matrix-weighted graph (BMWG)** framework
in which graph edges carry symmetric positive-definite (SPD) weights.

The accompanying paper studies three related questions:

1. **Deformation magnitude:** how much does an edge change across contexts?
2. **Deformation direction:** which multivariate directions strengthen or weaken?
3. **Structural incompatibility:** how incompatible is a new observation with a
   frozen reference graph?

Posterior deformation magnitude is quantified using affine-invariant
Riemannian geometry. Generalized eigenvalues provide signed directional
changes, and split-conformal calibration is used for observation-level
structural incompatibility.

**ConeMALA** is the geometry-aware MCMC inference engine used to obtain
posterior samples for the BMWG model. The BMWG statistical framework,
posterior deformation analysis, fixed-map construction, and calibrated
incompatibility analysis are the focus of this repository.

## Paper

**Papri Dey.**  
[Bayesian Matrix-Weighted Graphs for Context-Dependent Multivariate Relationships](https://openreview.net/forum?id=RhBMJ6DiHi).  
International Conference on Learning Representations
(**ICLR 2027**), accepted.



The posterior sampler used in this work is described separately in:

> Papri Dey.  
> *Geometry-Aware Langevin Sampling for Matrix-Valued Graph Learning.*  
> arXiv:2603.24913, 2026.

## Repository structure

```text
bayesian-matrix-valued-graphs/
│
├── README.md
├── LICENSE
├── CITATION.cff
├── DATA.md
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── gene_module_conemala_core.py
│   ├── scaffold_orbits.py
│   ├── scalar_edge_conemala.py
│   ├── scalar_edge_maps.py
│   └── tcga_brca_data.py
│
├── experiments/
│   ├── controlled_change/
│   ├── core_validation/
│   ├── meteostat/
│   └── tcga/
│
├── notebooks/
│   ├── 01_tcga_validation.ipynb
│   ├── 03_meteostat_context_geometry.ipynb
│   ├── 04_tcga_context_geometry.ipynb
│   ├── 04_tcga_scalar_edge_geometry.ipynb
│   └── 05_native_method_comparison.ipynb
│
├── results/
│   ├── controlled_change/
│   │   ├── structural_resolution/
│   │   └── native_competitor_comparison/
│   │
│   ├── meteostat/
│   │   ├── context_geometry/
│   │   └── ood_detection/
│   │
│   └── tcga/
│       ├── edge_maps/
│       ├── population_k5/
│       ├── topology_sensitivity/
│       ├── centering_sensitivity/
│       ├── patient_crossfit/
│       ├── five_score_ablation/
│       └── posterior_predictive/
│
├── figures/
│
└── docs/
    └── reproducibility.md
```

## Installation

The code was developed using Python 3.12.

Clone the repository and move to the repository root:

```bash
git clone https://github.com/<YOUR_GITHUB_USERNAME>/bayesian-matrix-valued-graphs.git
cd bayesian-matrix-valued-graphs
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Upgrade `pip` and install the required packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows, activate the environment using

```bash
.venv\Scripts\activate
```

All experiment commands should be run from the repository root.

## Running the experiments

The public experiment entry points are organized by scientific study:

```text
experiments/controlled_change/
experiments/meteostat/
experiments/tcga/
```

The paper-profile scripts use the command-line option

```bash
--profile paper
```

where supported.

For example, the primary TCGA K5 population analysis is run as

```bash
python experiments/tcga/run_experiment_C_scalar_k5_er.py --profile paper
```

and the TCGA centering-sensitivity analysis is run as

```bash
python experiments/tcga/run_experiment_C_scalar_centering.py --profile paper
```

The complete mapping from experiment scripts to result directories, figures,
tables, and numerical checks is provided in

```text
docs/reproducibility.md
```

The processed paper-facing outputs are stored under

```text
results/
```

## Main experiments

### Controlled structural-resolution study

The controlled study uses five modules of dimension three and evaluates two
families of planted structural change:

- sparse directional deformation;
- orientation deformation that preserves ordinary eigenvalues.

An independently generated same-truth dataset provides the finite-sample
no-change reference.

Processed results:

```text
results/controlled_change/structural_resolution/
results/controlled_change/native_competitor_comparison/
```

These directories support Figures 1, 2, 7, and 8 and Tables 1--5.

### Meteostat spatial geometry

The Meteostat study uses eight Bay Area weather stations and four variables:

- temperature,
- relative humidity,
- wind speed,
- pressure.

The analysis compares raw, anomaly, 12-hour innovation, regime-specific, and
season-specific spatial graph geometries.

Processed results:

```text
results/meteostat/context_geometry/
results/meteostat/ood_detection/
```

These directories support Figures 3--4 and Tables 6--9.

### TCGA-BRCA population analysis

The TCGA analysis uses 15 genes organized into five three-gene groups:

- **Immune:** `CD8A`, `GZMB`, `STAT1`
- **Metabolic:** `HK2`, `PKM`, `LDHA`
- **Structural/EMT:** `COL1A1`, `FN1`, `VIM`
- **Signalling:** `EGFR`, `MAPK1`, `MYC`
- **Epigenetic:** `DNMT1`, `EZH2`, `HDAC1`

For every module pair, a regularized CCA direction is learned without using
ER labels and is then frozen before ER-specific posterior inference.

Processed results:

```text
results/tcga/edge_maps/
results/tcga/population_k5/
results/tcga/topology_sensitivity/
results/tcga/centering_sensitivity/
```

These directories support Figures 5, 6, and 9, Table 10, and the fixed-map
identifiability audit.

### TCGA-BRCA patient-level analysis

Patient-level structural incompatibility is evaluated using five-fold
out-of-fold cross-fitting.

Processed results:

```text
results/tcga/patient_crossfit/
results/tcga/five_score_ablation/
results/tcga/posterior_predictive/
```

These directories support Tables 11--14 and Figure 10.

## Frozen-map identifiability audit

For the ten exact scalar CCA edge maps used in the TCGA-BRCA analysis, the
fixed-map identifiability matrix satisfies

```text
shape(M)                  = 120 x 10
rank(M)                   = 10
smallest singular value   = 1.335
condition number          ≈ 3.10
```

The archived audit is stored under

```text
results/tcga/edge_maps/
```

## Data availability

### TCGA-BRCA

TCGA-BRCA expression data are obtained through the UCSC Xena platform.

Raw TCGA data are not redistributed in this repository. The released code and
processed artifacts record the source cohort, gene list, normalization rule,
CCA regularization, frozen edge maps, and patient-level cross-fitting
configuration.

### Meteostat

Weather observations are obtained from Meteostat.

Raw Meteostat observations are not redistributed here. The experiment code
records station identifiers, the 2023 observation window, three-hour
aggregation, support transforms, chronological splitting, climatology
construction, and geographic graph construction.

See `DATA.md` for details.

## Processed results

Small CSV, JSON, and selected NPZ artifacts needed to inspect and reproduce
paper figures, tables, diagnostics, and numerical audits are included under
`results/`.

Large posterior-chain arrays, temporary caches, pilot runs, smoke tests, and
superseded development outputs are intentionally excluded.

## Notebooks

The notebooks provide paper-facing validation and inspection workflows:

```text
notebooks/01_tcga_validation.ipynb
notebooks/03_meteostat_context_geometry.ipynb
notebooks/04_tcga_context_geometry.ipynb
notebooks/04_tcga_scalar_edge_geometry.ipynb
notebooks/05_native_method_comparison.ipynb
```

The experiment scripts should be regarded as the primary reproduction entry
points; the notebooks provide an additional transparent inspection layer.

## Reproducibility

See

```text
docs/reproducibility.md
```

for:

- experiment-to-result mappings;
- figure and table mappings;
- expected numerical checks;
- TCGA frozen-map audits;
- information about excluded development artifacts.

## Citation

If you use this repository, please cite the accompanying paper.

GitHub citation metadata are provided in `CITATION.cff`.

## License

Code authored for this repository is released under the MIT License.

Third-party datasets and external software retain their own licenses and terms
of use. The MIT License does not grant redistribution rights for TCGA,
Meteostat, or other externally sourced data.
