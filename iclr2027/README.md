# BMWG — ICLR 2027 reproducibility guide

Papri Dey. **Bayesian Matrix-Weighted Graphs for Context-Dependent Multivariate Relationships.** Accepted at the International Conference on Learning Representations (ICLR 2027).

[Repository overview](https://github.com/papridey/bayesian-matrix-weighted-graphs) | [OpenReview](https://openreview.net/forum?id=RhBMJ6DiHi) | [arXiv:2609.08055](https://arxiv.org/abs/2609.08055)

This directory is a reproducibility snapshot of the accepted-paper implementations and supplied numerical results. It is separate from the earlier repository implementation so that existing notebooks and code remain usable without changing their imports. The exact revised ConeMALA kernel appears once within this snapshot, in `src/gene_module_conemala_core.py`; the revision drivers import it using `PYTHONPATH`. No ongoing dynamic-BMWG/ICML research is included.

## Quick start

From the repository root:

```bash
cd iclr2027
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
export MPLBACKEND=Agg
python tests/verify_reported_tables.py
```

The [verification program](https://github.com/papridey/bayesian-matrix-weighted-graphs/blob/main/iclr2027/tests/verify_reported_tables.py) reconstructs the entries in Tables 2, 4, 5, 10–14 from the archived numerical data and checks agreement at the paper's printed precision. It verifies the recorded core and scaling-driver hashes. This is a numerical-summary verification, not an independent rerun of the paper's MCMC experiments.

To test that the sampler runs, using very short chains (not evidence for the paper):

```bash
python experiments/revision/run_bmwg_scalability.py \
  --profile smoke --sizes 5 --seeds 11 --output-dir runs/smoke_scalability
```

Expect convergence gates to fail at this deliberately tiny budget.

## Experiment map

| Accepted manuscript | Code | Archived output |
| --- | --- | --- |
| Misspecification, Table 2 and Fig. 3 | `experiments/revision/run_bmwg_misspecification.py`, `plot_misspec_lambda.py` | `results_rebuttal/misspecification/paper/` |
| Scalability, Tables 4–5 and Figs. 4–6 | `experiments/revision/run_bmwg_scalability.py`, `plot_bmwg_scalability.py` | `results_rebuttal/scalability/paper/scaling_by_seed_all25.csv` |
| Controlled recovery, Tables 6–8 and associated figures | `experiments/controlled_change/run_experiment_A_controlled_change.py`, `make_experiment_A_figures.py` | Earlier large results or fresh run required |
| Native comparisons, Tables 1 and 9 | `experiments/controlled_change/run_experiment_A_native_competitor_comparison.py`, `run_PSV15_multiGGM.R`, `make_experiment_A_native_comparison_figures.py` | Earlier large results or fresh run required |
| Isotropic ablation, Tables 10–11 and Fig. 9 | `experiments/controlled_change/run_experiment_A_native_competitor_comparison_with_isotropic_bmwg.py`, `make_bmwg_isotropic_ablation_figures.py` | `results/experiment_A/bmwg_isotropic_ablation/paper/` |
| MAP comparison, Table 12 | `experiments/revision/run_bmwg_map_ablation.py`, `experiment_common.py` | `results_rebuttal/map_full_refined/` |
| Prior sensitivity and draw uncertainty, Tables 13–14 | `experiments/revision/run_bmwg_prior_sensitivity.py`, `analyze_bmwg_prior_draws.py` | `results_rebuttal/prior_full/` |
| Meteostat, Tables 15–18; Appendix E | `experiments/meteostat/` | Earlier large results or fresh run required |
| TCGA population-level analysis, Table 19; Appendix F | `experiments/tcga/` | Earlier large results or fresh run required |

Figure PDFs directly referenced by the accepted manuscript and present in the supplied manuscript source archive are in [`reported_figures/`](https://github.com/papridey/bayesian-matrix-weighted-graphs/tree/main/iclr2027/reported_figures). They are copies, not newly inferred plots. Main schematic drawn directly in LaTeX is not a separate figure file.

## Regenerate plots from the included records

Run from `iclr2027/` with the environment above active.

```bash
python experiments/revision/plot_bmwg_scalability.py \
  --input results_rebuttal/scalability/paper/scaling_by_seed_all25.csv \
  --out runs/scalability_figures

python experiments/controlled_change/make_bmwg_isotropic_ablation_figures.py \
  --output-dir runs/isotropic_figures

mkdir -p runs/misspec_figures
cp results_rebuttal/misspecification/paper/summary_*.csv runs/misspec_figures/
python experiments/revision/plot_misspec_lambda.py runs/misspec_figures
```

Use the complete 25-row scaling CSV, not the partial 50/100-node aggregate from the last batch. Timing depends strongly on CPU, BLAS and threading. The archived audit records an Apple M3 machine; effective single-thread operation was requested but not independently verified by threadpoolctl.

## Rerun numerical experiments

Full chains are expensive. Preserve the archived summaries and write new results to fresh directories rather than replacing them.

**Misspecification** (the archived configuration lists the exact paper profile and scenarios):

```bash
python experiments/revision/run_bmwg_misspecification.py \
  --profile paper --output-dir runs/misspecification
```

**Scalability** (all five sizes and five seeds):

```bash
python experiments/revision/run_bmwg_scalability.py \
  --profile paper --sizes 5,10,20,50,100 \
  --seeds 11,22,33,44,55 --topologies cycle --dimensions 3 \
  --n-obs 500 --blas-threads 1 --strict --save-samples \
  --output-dir runs/scalability
```

**Controlled experiment** (the native and isotropic drivers expect this canonical path):

```bash
python experiments/controlled_change/run_experiment_A_controlled_change.py \
  --profile paper --seeds 11 22 33 44 55

python experiments/controlled_change/make_experiment_A_figures.py --profile paper
```

Alternatively, supply the original final controlled-experiment paper results at `results/experiment_A/controlled_structural_change_v2/paper/` (local copy or symlink, not committed). Use the final ICLR data, not an assumed-equivalent September version. It must contain the original config, summary files, generated truth/observation arrays and posterior draws. The known final local source is the anonymous submission's corresponding paper directory. Verify array identities/configuration if reusing an earlier source.

**Native competitors and isotropic ablation**:

```bash
python experiments/controlled_change/run_experiment_A_native_competitor_comparison.py \
  --profile paper
Rscript experiments/controlled_change/run_PSV15_multiGGM.R --profile paper
python experiments/controlled_change/make_experiment_A_native_comparison_figures.py

python experiments/controlled_change/run_experiment_A_native_competitor_comparison_with_isotropic_bmwg.py \
  --profile paper --isotropic-only \
  --isotropic-burn-in 2000 --isotropic-retained 4000 --isotropic-thin 5 \
  --output-dir runs/isotropic
```

The R baseline also requires R and the `multiGGM` package (see R script for its I/O and options). The original R/package version was not supplied; R was not executed for this packaging check.

**MAP point-estimate comparison**:

```bash
DATA_ROOT="results/experiment_A/controlled_structural_change_v2/paper"
python experiments/revision/run_bmwg_map_ablation.py \
  --data-root "$DATA_ROOT" --samples-root "$DATA_ROOT" \
  --seeds 11,22,33,44,55 --sample-sizes 200,500,1000 \
  --families sparse,orientation --effects 0.5,0.75,1.0,1.5 \
  --starts 3 --maxiter 2000 --grad-tol 0.001 --strict \
  --output-dir runs/map_refined
```

The exact original `--maxiter` invocation was not recorded in the supplied logs; 2000 is a suggested rerun limit. The historical refined CSV and optimizer records contain all 120 passing comparisons. Use the existing original posterior samples for the matched posterior-mean comparison.

**Prior sensitivity**:

```bash
python experiments/revision/run_bmwg_prior_sensitivity.py \
  --data-root "$DATA_ROOT" --seeds 11,22,33,44,55 \
  --sample-sizes 500 --families sparse,orientation --effects 1.0 \
  --nus 4,5,10 --chains 4 --burn-in 4000 --retained 12000 --thin 10 \
  --step-size 0.008 --save-samples --fail-on-gate \
  --output-dir runs/prior_full

python experiments/revision/analyze_bmwg_prior_draws.py \
  --data-root "$DATA_ROOT" --prior-root runs/prior_full \
  --pairs 8000 --sign-tol 0.05
```

The prior driver's defaults provide a starting rerun recipe; the supplied fit summaries record diagnostics, but not the exact historical step-size settings for every fit. Verify the actual historical invocation and tune each setting when necessary before describing a rerun as exact. In the archived CSV, all 30 condition-prior combinations passed. The analysis does not evaluate the same-truth detection rule under varying prior concentration.

**Meteostat**: the script downloads/builds long-form public weather observations if a suitable local CSV is absent. Preserve the original CSV or fix the original data snapshot for exact comparison. For an end-to-end paper-profile run:

```bash
python experiments/meteostat/run_experiment_B_meteostat_context_geometry.py \
  --profile paper --output-dir results/experiment_B/meteostat_context_geometry_paper
python experiments/meteostat/make_experiment_B_figures.py \
  --results-dir results/experiment_B/meteostat_context_geometry_paper
python experiments/meteostat/run_experiment_D_v3_R4_budgeted_robust.py
python experiments/meteostat/make_experiment_D_sensitivity_figure.py
```

**TCGA-BRCA**: use the public expression/clinical data specified by the TCGA code, subject to their distribution conditions. No patient-level files are included in this package.

```bash
python experiments/tcga/verify_experiment_C_scalar_edge_maps.py
python experiments/tcga/run_experiment_C_scalar_k5_er.py --profile paper
python experiments/tcga/run_experiment_C_scalar_centering.py --profile paper
python experiments/tcga/run_experiment_C_scalar_topology_sensitivity.py --profile pilot
python experiments/tcga/make_experiment_C_scalar_figures.py
```

Check the original final topology diagnostic run configuration before declaring exact reproduction. The Stage C0 driver came from the earlier repository because it was absent from the revision selection; its command-line import was checked but its scientific equivalence was not independently established. The older patient-level crossfit study and dynamic BMWG work are outside this release.

## Validation and limitations

- The revision archive contains the later, corrected MAP code with three initializations, optional BFGS polishing, and an L-BFGS-B restart. No numerical algorithm was changed for this snapshot.
- The two supplied revised core files were byte-identical; their SHA-256 matches the recorded benchmark and misspecification run. The old repository's core differs, which is why it is retained separately rather than substituted.
- All eight revision tables (2, 4, 5, 10–14) were checked against the archived values. The 25 scalability runs passed both gates; 120 MAP comparisons passed, 120 isotropic comparisons were available and 30 prior combinations passed. The repulsive boundary case in misspecification has different diagnostic behavior; failed gate counts are preserved, not concealed.
- The scalability, isotropic and misspecification plotting commands ran; the 22 Python CLI help checks succeeded; a scalability smoke run completed, with convergence gates failing as expected at a smoke budget.
- Posterior arrays, large original datasets, final native/controlled/weather/TCGA numerical outputs, and exact historical settings not present in the supplied selection are not included. These were not rerun or verified against their paper tables here. The all-25 scalability CSV is present, but detailed per-seed files from the final archive exist for only the last 10 runs.
- One prior-analysis configuration had local personal paths replaced with relative paths; scientific values were unchanged. The earlier failed MAP run, debug logs, checkpoints, raw sample arrays and reviewer-only material are omitted.
- This is a verified revision-summary snapshot with runnable source and instructions; it should not be described as a fully independently reproduced end-to-end release until the remaining data and execution checks are completed.

See the [validation report](https://github.com/papridey/bayesian-matrix-weighted-graphs/blob/main/iclr2027/validation.txt) for the automated check output. The parent repository's [MIT License](https://github.com/papridey/bayesian-matrix-weighted-graphs/blob/main/LICENSE) and [citation metadata](https://github.com/papridey/bayesian-matrix-weighted-graphs/blob/main/CITATION.cff) apply; cite the accompanying ICLR paper using its exact title and OpenReview link above.
