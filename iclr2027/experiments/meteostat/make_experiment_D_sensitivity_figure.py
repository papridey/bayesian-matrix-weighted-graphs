#!/usr/bin/env python3
"""
make_experiment_D_sensitivity_figure.py
=======================================
Create the Experiment-D operating-sensitivity figure from the CSV written by
run_experiment_D_v3_meteostat_ood_conformal.py.

This script does NOT rerun Experiment B, recompute graph energy, or change the
selected primary model.  It only visualizes the prespecified FPR-budget
sensitivity analysis.

Recommended run:
python3 -u experiments/meteostat/make_experiment_D_sensitivity_figure.py \
  --results-dir results/experiment_D/meteostat_ood_conformal_v3
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        default="results/experiment_D/meteostat_ood_conformal_v3",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output PDF path. Defaults inside results directory.",
    )
    args = parser.parse_args()

    results = Path(args.results_dir)
    csv_path = results / "ood_sensitivity_curve.csv"
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    df = pd.read_csv(csv_path).sort_values("validation_fpr_budget")

    x = df["validation_fpr_budget"].to_numpy(dtype=float)
    val_tpr = df["validation_tpr"].to_numpy(dtype=float)
    test_tpr = df["final_test_tpr"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    ax.plot(x, val_tpr, marker="o", label="Validation TPR")
    ax.plot(x, test_tpr, marker="s", label="Locked final-test TPR")

    if "is_primary_fpr_budget" in df.columns:
        primary = df[df["is_primary_fpr_budget"].astype(bool)]
        if len(primary) == 1:
            xp = float(primary.iloc[0]["validation_fpr_budget"])
            yp = float(primary.iloc[0]["final_test_tpr"])
            ax.scatter([xp], [yp], s=70, zorder=5, label="Primary 5% budget")

    ax.set_xlabel("Allowed validation ID false-positive rate")
    ax.set_ylabel("OOD sensitivity (TPR)")
    ax.set_xlim(left=0.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()

    output = (
        Path(args.output)
        if args.output is not None
        else results / "figD_sensitivity_fpr_budget.pdf"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)

    print(f"saved: {output.resolve()}")


if __name__ == "__main__":
    main()
