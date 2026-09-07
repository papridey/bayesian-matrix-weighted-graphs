# Reproducibility Guide

This document maps the released implementation and processed outputs to the
experiments, figures, and tables in

> Papri Dey,  
> *Bayesian Matrix-Valued Graphs for Learning Context-Dependent Multivariate
> Relationships*, 2026.

The public repository contains the paper-facing implementation, compact
processed summaries, diagnostic audits, and selected artifacts needed to
inspect and reproduce the reported analyses.

Pilot runs, smoke tests, temporary caches, superseded development outputs, and
large posterior-chain arrays are intentionally excluded.

---

## 1. Software environment

The experiments were developed using Python 3.12.

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

All commands should be run from the repository root so that relative paths to
`src/`, `experiments/`, and `results/` resolve consistently.

Paper-profile scripts use

```bash
--profile paper
```

where supported.

---

## 2. Repository organization

Reusable implementation:

```text
src/
```

Experiment code:

```text
experiments/
├── controlled_change/
├── core_validation/
├── meteostat/
└── tcga/
```

Processed paper-facing results:

```text
results/
├── controlled_change/
│   ├── structural_resolution/
│   └── native_competitor_comparison/
│
├── meteostat/
│   ├── context_geometry/
│   └── ood_detection/
│
└── tcga/
    ├── edge_maps/
    ├── population_k5/
    ├── topology_sensitivity/
    ├── centering_sensitivity/
    ├── patient_crossfit/
    ├── five_score_ablation/
    └── posterior_predictive/
```

---

# 3. Controlled structural-resolution study

## 3.1 Design

The controlled study uses five modules of dimension

```text
d = 3
```

connected by a fixed six-edge scaffold.

The experiment uses

```text
independent generating seeds:  5
sample sizes:                  200, 500, 1000
target AIRM distances:         0.50, 0.75, 1.00, 1.50
perturbation families:         sparse, orientation
```

For each generating seed, a fresh baseline truth is sampled and held fixed
while the controlled perturbations are applied.

A second independently generated dataset from the same truth provides the
finite-sample no-change reference.

Smaller sample sizes use nested prefixes of the corresponding `n = 1000`
dataset.

Processed outputs:

```text
results/controlled_change/structural_resolution/
```

## 3.2 Paper outputs

This directory supports:

- Figure 1: detection boundary and finite-sample null contraction;
- Table 2: detection fractions;
- Table 3: same-truth posterior separation;
- Table 4: deformation magnitude and directional recovery.

## 3.3 Numerical checks

A correct paper-profile reproduction should recover approximately

```text
mean same-truth AIRM distance

n = 200      1.052
n = 500      0.636
n = 1000     0.449
```

All 165 required posterior fits in the reported study pass the numerical
diagnostic gate.

At planted deformation `D* = 1`, the reported orientation-detection rates are

```text
n = 200      0/5
n = 500      4/5
n = 1000     5/5
```

and the sparse-deformation rates are

```text
n = 200      0/5
n = 500      1/5
n = 1000     3/5
```

---

# 4. Native comparator study

Processed outputs:

```text
results/controlled_change/native_competitor_comparison/
```

The comparison includes:

- BMVG;
- DWW14 fused graphical lasso;
- PSV15 Bayesian multiple GGM;
- Flury84 common principal components.

Each competitor is evaluated using its native statistical formulation rather
than being forced into the BMVG matrix-edge parameterization.

The complete comparison contains

```text
5 seeds
x 3 sample sizes
x 4 deformation magnitudes
x 2 perturbation families
= 120 paired conditions
```

## Paper outputs

This directory supports:

- Figure 2: candidate-precision and directional comparison;
- Table 1: precision, deformation, and paired-comparison summaries;
- Figure 7: full-grid differential-precision recovery;
- Figure 8: changed-pair localization;
- Table 5: full-grid localization summary.

At `D* = 1` and `n = 1000`, BMVG has the smallest candidate-context precision
error for both perturbation families, while FGL can be more accurate for the
aggregate precision change under orientation perturbations.

The edge-level leading-axis error in the orientation comparison is
approximately

```text
BMVG          4.05 degrees
Flury84 CPC  25.29 degrees
```

---

# 5. Meteostat context geometry

Processed outputs:

```text
results/meteostat/context_geometry/
```

The analysis uses calendar year 2023 from eight Bay Area weather stations.

Each station contains four variables:

```text
temperature
relative humidity
wind speed
pressure
```

Observations are aggregated to three-hour means.

The three global representations are:

```text
raw
anomaly
12-hour innovation
```

Additional descriptive contexts consist of four training-derived weather
regimes and four seasons.

## Paper outputs

This directory supports:

- Figure 3: global and seasonal graph separation;
- Figure 4: ordinary and generalized directional structure;
- Table 6: regime and seasonal separations;
- Table 7: variable-level summaries;
- Table 8: largest anomaly--innovation edge changes.

## Numerical checks

The principal mean edgewise AIRM separations are approximately

```text
raw vs anomaly          0.887
raw vs innovation       3.184
anomaly vs innovation   3.576
between regimes         2.800
between seasons         3.511
```

The largest seasonal mean separation is autumn--spring:

```text
4.168
```

The leading ordinary eigenmode remains predominantly pressure-associated,
while the strongest sign-certain anomaly-to-innovation deformation directions
are dominated primarily by wind speed and relative humidity.

---

# 6. Meteostat distribution-shift detection

Processed outputs:

```text
results/meteostat/ood_detection/
```

Six candidate daily graph-structural summaries are selected using validation
data subject to a validation false-positive-rate constraint.

The final selected statistic is the trimmed mean.

## Paper output

This directory supports Table 9 and the distribution-shift analysis in the
main text.

## Numerical checks

Chronological test performance is approximately

```text
AUROC    0.835
AUPRC    0.848
```

At the primary validation-ID FPR budget of `0.05`:

```text
test TPR    0.36
test FPR    0.00
```

This experiment is interpreted as an empirical chronological operating-point
analysis rather than an exact conformal guarantee.

---

# 7. TCGA-BRCA data and frozen edge maps

The TCGA-BRCA analysis uses 1097 unique primary tumors.

The 15-gene testbed is

```text
Immune
    CD8A
    GZMB
    STAT1

Metabolic
    HK2
    PKM
    LDHA

Structural/EMT
    COL1A1
    FN1
    VIM

Signalling
    EGFR
    MAPK1
    MYC

Epigenetic
    DNMT1
    EZH2
    HDAC1
```

The source expression dataset uses the `PKM2` field for PKM, so the data loader
applies the documented alias

```text
PKM <- PKM2
```

Raw TCGA data are not redistributed.

---

# 8. Frozen scalar edge maps

Processed outputs:

```text
results/tcga/edge_maps/
```

For each of the ten module pairs, the leading regularized-CCA coordinate is
estimated from pooled expression without using ER labels.

The edge maps are then frozen before ER-specific posterior inference.

Important released artifacts include

```text
common_gene_normalization.csv
five_cycle_pair_incidence.csv
scalar_edge_map_loadings.csv
scalar_edge_map_audit.csv
scalar_edge_map_provenance.json
scalar_edge_maps.npz
scalar_edge_identifiability_audit.csv
```

## Paper outputs

This directory supports:

- Figure 9: label-blind edge-map audit;
- Appendix B.7: fixed-map identifiability verification.

## Identifiability audit

For the exact ten frozen maps used in the paper,

```text
M shape                  120 x 10
rank(M)                  10
smallest singular value  1.335
condition number         approximately 3.10
```

Thus the ten scalar mapped edge weights are numerically identifiable for the
specific frozen maps used in the TCGA-BRCA analysis.

---

# 9. TCGA K5 population comparison

Primary command:

```bash
python experiments/tcga/run_experiment_C_scalar_k5_er.py --profile paper
```

Processed outputs:

```text
results/tcga/population_k5/
```

The primary scaffold is the complete graph on five modules and contains all ten
module pairs.

Usable ER labels give

```text
ER-negative   179
ER-positive   601
```

## Paper outputs

This directory supports:

- Figure 5;
- Table 10.

## Numerical checks

The mean K5 edgewise AIRM separation is approximately

```text
0.5368
```

Six of the ten 90% signed-change intervals exclude zero.

The strongest ER-associated reconfiguration is

```text
Structural/EMT -- Signalling
```

with

```text
signed log ratio eta     approximately 1.625
posterior mean ratio     approximately 5.08
```

---

# 10. TCGA topology sensitivity

Processed outputs:

```text
results/tcga/topology_sensitivity/
```

The K5 results are compared with all 12 labeled five-cycle scaffolds.

## Paper output

This directory supports Figure 6(a).

## Numerical checks

K5 and cycle-average edge distances have approximately

```text
Pearson r       0.990
Spearman rho    0.988
```

Structural/EMT--Signalling ranks first in all six five-cycle scaffolds
containing that edge.

---

# 11. TCGA centering sensitivity

Primary command:

```bash
python experiments/tcga/run_experiment_C_scalar_centering.py --profile paper
```

Processed outputs:

```text
results/tcga/centering_sensitivity/
```

The full-cohort scaling and frozen CCA maps are retained while ER-specific
means are removed.

## Paper output

This directory supports Figure 6(b).

## Numerical checks

```text
primary mean edge AIRM          0.536816
ER-mean-removed mean AIRM       0.505015
fraction retained               94.08%
Spearman rank correlation       1.000
```

---

# 12. TCGA patient-level cross-fitting

Processed outputs:

```text
results/tcga/patient_crossfit/
```

The 601 ER-positive and 179 ER-negative labeled tumors are partitioned into
five outer folds.

Within each outer fold, all data-dependent quantities are refitted using the
appropriate training data, including:

- gene normalization;
- pair-specific regularized-CCA maps;
- ER-positive BMVG posterior;
- score scaling.

A separate clean ER-positive subset is used for split-conformal calibration.

Each labeled patient therefore receives one out-of-fold score from a model
that did not use that patient for fitting, map construction, or calibration.

## Paper outputs

This directory supports:

- Figure 10;
- Table 13.

## Numerical checks

Pooling the 780 out-of-fold predictions gives

```text
AUROC    0.780
AUPRC    0.465
```

with stratified-bootstrap 95% intervals approximately

```text
AUROC    [0.742, 0.814]
AUPRC    [0.409, 0.529]
```

At `alpha = 0.05`:

```text
TPR          0.229
FPR          0.078
precision    0.466
specificity  0.922
```

---

# 13. TCGA five-score patient-level ablation

Processed outputs:

```text
results/tcga/five_score_ablation/
```

The five scores are:

1. raw projected magnitude;
2. unweighted CCA contrasts;
3. independent-edge precision;
4. empirical covariance;
5. mapped BMVG energy.

## Paper outputs

This directory supports:

- Table 11: pooled five-score comparison;
- Table 12: foldwise comparison.

## Pooled numerical checks

Approximate AUROC/AUPRC values are

```text
Raw projected magnitude       0.779 / 0.456
Unweighted CCA contrasts      0.718 / 0.425
Independent-edge precision    0.775 / 0.465
Empirical covariance          0.797 / 0.523
Mapped BMVG energy            0.780 / 0.465
```

The mapped BMVG energy improves clearly over the unweighted CCA-contrast
baseline but does not outperform empirical covariance for patient ranking in
this 15-gene testbed.

---

# 14. Posterior-predictive scoring ablation

Processed outputs:

```text
results/tcga/posterior_predictive/
```

The primary posterior-mean energy is compared with

- plug-in Gaussian surprisal;
- full posterior-predictive surprisal.

## Paper output

This directory supports Table 14.

## Numerical checks

```text
Posterior-mean energy
    AUROC  0.780
    AUPRC  0.465

Full posterior predictive
    AUROC  0.780
    AUPRC  0.465
```

The pooled posterior-mean and full posterior-predictive scores have Spearman
correlation approximately

```text
1.0000
```

Thus posterior integration changes absolute surprisal but does not materially
change patient ranking in this testbed.

---

# 15. Paper-output map

| Paper item | Result directory |
|---|---|
| Figure 1 | `results/controlled_change/structural_resolution/` |
| Figure 2 | `results/controlled_change/native_competitor_comparison/` |
| Table 1 | `results/controlled_change/native_competitor_comparison/` |
| Tables 2--4 | `results/controlled_change/structural_resolution/` |
| Table 5 | `results/controlled_change/native_competitor_comparison/` |
| Figures 7--8 | `results/controlled_change/native_competitor_comparison/` |
| Figures 3--4 | `results/meteostat/context_geometry/` |
| Tables 6--8 | `results/meteostat/context_geometry/` |
| Table 9 | `results/meteostat/ood_detection/` |
| Figure 5 | `results/tcga/population_k5/` |
| Figure 6(a) | `results/tcga/topology_sensitivity/` |
| Figure 6(b) | `results/tcga/centering_sensitivity/` |
| Figure 9 | `results/tcga/edge_maps/` |
| Table 10 | `results/tcga/population_k5/` |
| Tables 11--12 | `results/tcga/five_score_ablation/` |
| Figure 10 | `results/tcga/patient_crossfit/` |
| Table 13 | `results/tcga/patient_crossfit/` |
| Table 14 | `results/tcga/posterior_predictive/` |

---

# 16. MCMC diagnostics

Reported posterior analyses use multiple independent chains.

Diagnostics include:

- rank-normalized split-R-hat;
- effective sample size (ESS);
- production acceptance rate;
- numerical-failure counts.

These diagnostics support numerical stability of the reported posterior
samples but do not constitute finite-time proofs of MCMC convergence.

---

# 17. Files intentionally excluded

The public repository intentionally omits

```text
pilot runs
smoke tests
development archives
temporary checkpoints
local caches
Python bytecode
superseded result directories
large posterior-chain arrays
raw TCGA data
raw Meteostat data
```

Compact paper-facing summaries and numerical audits are retained.

---

# 18. Recommended reproduction order

A complete reproduction should proceed in the following order:

```text
1. Install the Python environment.
2. Run the controlled structural-resolution study.
3. Run the native comparator analysis.
4. Acquire and preprocess Meteostat observations.
5. Run the Meteostat context-geometry analysis.
6. Run the Meteostat distribution-shift analysis.
7. Acquire TCGA-BRCA expression data.
8. Construct and freeze the scalar CCA edge maps.
9. Verify the fixed-map identifiability audit.
10. Run the TCGA K5 population analysis.
11. Run topology and centering sensitivity analyses.
12. Run five-fold patient-level cross-fitting.
13. Run the five-score patient-level ablation.
14. Run the posterior-predictive scoring ablation.
15. Regenerate paper figures and tables from the processed outputs.
```

Exact command-line entry points should be run from the repository root.

---

## Contact

Questions about implementation or reproducibility can be submitted through the
GitHub issue tracker.