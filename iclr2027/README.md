# Bayesian Matrix-Weighted Graphs (BMWG)

Official implementation accompanying:

**Papri Dey.**  
*Bayesian Matrix-Weighted Graphs for Context-Dependent
Multivariate Relationships.*  
International Conference on Learning Representations
(**ICLR 2027**), accepted.

[OpenReview](https://openreview.net/forum?id=RhBMJ6DiHi) |
[arXiv](https://arxiv.org/abs/2609.08055)

## Overview

Bayesian matrix-weighted graphs (BMWG) provide a framework
for modeling context-dependent multivariate relationships
using symmetric positive-definite matrix-valued edge weights.

The framework combines:

- Bayesian inference on matrix-weighted graphs.
- Affine-invariant Riemannian geometry for quantifying
  structural changes.
- Generalized eigenvalue analysis for identifying
  directional changes in multivariate interactions.
- Geometry-aware posterior sampling using ConeMALA.
- Finite-sample calibration for distinguishing structural
  changes from sampling variability.

The methodology is evaluated through controlled numerical
experiments, Meteostat weather observations, and TCGA-BRCA
gene-expression data.

## ICLR 2027 Reproducibility Package

**The recommended starting point for reproducing the accepted
paper is the [`iclr2027/`](iclr2027/) directory.**

The package includes:

- Revised BMWG and ConeMALA implementations.
- Controlled experiments and baseline comparisons.
- Scalability and model-misspecification experiments.
- Isotropic and MAP ablation studies.
- Prior sensitivity and posterior uncertainty analysis.
- Archived numerical summaries and manuscript figures.
- Automated verification of reported numerical tables.

See the [detailed reproducibility instructions](iclr2027/README.md)
for experiment configurations, dependencies, commands, and
limitations.

## Quick Start

```bash
git clone https://github.com/papridey/bayesian-matrix-weighted-graphs.git
cd bayesian-matrix-weighted-graphs/iclr2027

python3 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"

python tests/verify_reported_tables.py
```

The verification script checks Tables 2, 4, 5, and 10–14
against the archived numerical summaries.

See the [validation report](iclr2027/validation.txt) for
the recorded verification results. Full experimental reruns
may require additional data and computational resources.

## Repository Organization

| Directory | Description |
| --- | --- |
| `iclr2027/` | Accepted-paper reproducibility package |
| `src/` | Earlier core implementation |
| `experiments/` | Earlier experimental workflows |
| `notebooks/` | Earlier analysis notebooks |
| `results/` | Earlier processed numerical results |
| `figures/` | Earlier experimental figures |
| `docs/` | Supplementary documentation |

Earlier implementations and results are retained for
historical reproducibility.

## Related Work

The geometry-aware posterior sampler is described separately in:

Papri Dey.  
[Geometry-Aware Langevin Sampling for Matrix-Valued Graph Learning](https://arxiv.org/abs/2603.24913).

## Citation

Please cite the accompanying ICLR 2027 paper when using
this repository.

Citation metadata are provided in [CITATION.cff](CITATION.cff).

## License

The software is released under the [MIT License](LICENSE).
Third-party datasets and software remain subject to their
respective licenses and terms of use.
