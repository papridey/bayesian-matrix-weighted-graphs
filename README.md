# Bayesian Matrix-Weighted Graphs (BMWG)

Research code and reproducibility resources accompanying:

**Papri Dey.**  
*Bayesian Matrix-Weighted Graphs for Context-Dependent Multivariate Relationships.*  
International Conference on Learning Representations (**ICLR 2027**), accepted.

[OpenReview](https://openreview.net/forum?id=RhBMJ6DiHi) | [arXiv:2609.08055](https://arxiv.org/abs/2609.08055) | [ICLR 2027 reproducibility package](https://github.com/papridey/bayesian-matrix-weighted-graphs/tree/main/iclr2027)

## Overview

Bayesian matrix-weighted graphs (BMWG) model multivariate relationships using symmetric positive-definite matrix-valued edge weights. Unlike scalar-weighted graphs, they describe how interactions vary across directions in feature space and how those interactions change across contexts.

The framework combines Bayesian graph inference, affine-invariant Riemannian geometry for measuring edge changes, generalized eigenvalue analysis for identifying directional changes, and same-truth references for distinguishing structural change from finite-sample variation. Posterior sampling uses the geometry-aware ConeMALA algorithm.

The paper evaluates the framework through controlled numerical experiments and applications to Meteostat weather observations and TCGA-BRCA gene-expression data.

## ICLR 2027 reproducibility package

**Start with the [detailed ICLR 2027 instructions](https://github.com/papridey/bayesian-matrix-weighted-graphs/blob/main/iclr2027/README.md).** The `iclr2027/` directory contains the revised implementation, experimental scripts, selected archived outputs, and manuscript figures.

The package covers controlled recovery and baseline comparisons, scalability, model misspecification, isotropic and MAP ablations, prior sensitivity, and posterior uncertainty. The detailed instructions map experiments to the accepted manuscript and identify the data or additional runs needed for full reproduction.

## Quick start

Clone the repository and use the ICLR 2027 environment:

```bash
git clone https://github.com/papridey/bayesian-matrix-weighted-graphs.git
cd bayesian-matrix-weighted-graphs/iclr2027

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

export PYTHONPATH="$PWD/src"
export MPLBACKEND=Agg

python tests/verify_reported_tables.py
```

The verification script checks the archived numerical summaries for Tables 2, 4, 5, and 10–14 at the precision reported in the paper. See the [validation report](https://github.com/papridey/bayesian-matrix-weighted-graphs/blob/main/iclr2027/validation.txt) for the recorded checks.

This validation is not a full independent rerun of the experiments. Some full-scale runs require additional data, original posterior samples, or substantial computational resources. See the detailed instructions for the scope and limitations of the archived results, as well as commands for rerunning the experiments.

## Repository organization

| Directory | Contents |
| --- | --- |
| [`iclr2027/`](https://github.com/papridey/bayesian-matrix-weighted-graphs/tree/main/iclr2027) | Revised implementation and accepted-paper reproducibility package |
| [`src/`](https://github.com/papridey/bayesian-matrix-weighted-graphs/tree/main/src) | Earlier core implementation |
| [`experiments/`](https://github.com/papridey/bayesian-matrix-weighted-graphs/tree/main/experiments) | Earlier experimental workflows |
| [`notebooks/`](https://github.com/papridey/bayesian-matrix-weighted-graphs/tree/main/notebooks) | Earlier analysis notebooks |
| [`results/`](https://github.com/papridey/bayesian-matrix-weighted-graphs/tree/main/results) | Earlier processed results |
| [`figures/`](https://github.com/papridey/bayesian-matrix-weighted-graphs/tree/main/figures) | Earlier figures |
| [`docs/`](https://github.com/papridey/bayesian-matrix-weighted-graphs/tree/main/docs) | Supplementary documentation |

The earlier implementation and its artifacts are retained for historical reproducibility. Consult the [earlier reproducibility documentation](https://github.com/papridey/bayesian-matrix-weighted-graphs/blob/main/docs/reproducibility.md) when working with those files. For the accepted paper, use the instructions and dependencies within `iclr2027/`.

## Related work

The geometry-aware posterior sampling algorithm is described separately in:

Papri Dey. [Geometry-Aware Langevin Sampling for Matrix-Valued Graph Learning](https://arxiv.org/abs/2603.24913). arXiv:2603.24913, 2026.

## Citation

If you use this repository, please cite the accompanying ICLR 2027 paper. Citation metadata are available in [CITATION.cff](https://github.com/papridey/bayesian-matrix-weighted-graphs/blob/main/CITATION.cff).

## License

Code authored for this repository is released under the [MIT License](https://github.com/papridey/bayesian-matrix-weighted-graphs/blob/main/LICENSE). Third-party datasets and software remain subject to their own licenses and distribution terms.
