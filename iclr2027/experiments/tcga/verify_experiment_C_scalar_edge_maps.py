#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage C0: build/audit the r=1 label-blind scalar edge maps. No ER labels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def find_repo_root(start: Path) -> Path:
    for candidate in (start.resolve(), *start.resolve().parents):
        if (candidate / "src" / "gene_module_conemala_core.py").exists():
            return candidate
    raise FileNotFoundError("repository root not found")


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


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def run(args):
    out = (REPO_ROOT / args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    expr = data.ensure_expression_file(
        REPO_ROOT,
        args.expression_path,
        not args.no_ssl_verify,
    )
    panel = data.load_primary_panel(expr)

    edges = scaff.complete_graph_edges(core.M)
    maps = sem.fit_all_maps(panel.y, edges, ridge=args.cca_ridge)

    sem.save_maps(out / "scalar_edge_maps.npz", maps)
    sem.audit_table(maps).to_csv(out / "scalar_edge_map_audit.csv", index=False)
    sem.loading_table(maps).to_csv(out / "scalar_edge_map_loadings.csv", index=False)
    scaff.audit_five_cycle_balance().to_csv(
        out / "five_cycle_pair_incidence.csv",
        index=False,
    )

    pd.DataFrame(
        {
            "gene": core.GENES,
            "full_cohort_mean": panel.gene_mean,
            "full_cohort_sd": panel.gene_sd,
        }
    ).to_csv(out / "common_gene_normalization.csv", index=False)

    lifts = sem.build_edge_lifts(maps, edges, p=panel.p)
    q = 0.5 * np.eye(panel.p)
    for b in lifts:
        q += b @ b.T

    min_eig = float(np.linalg.eigvalsh(0.5 * (q + q.T)).min())
    gauge = sem.gauge_invariance_audit(panel.y, maps[edges[0]])
    audit = sem.audit_table(maps)

    provenance = {
        "build": "Experiment_C_r1_scalar_edge_maps_v1",
        "map_method": "label-blind regularized pairwise CCA; leading direction only",
        "edge_dimension": 1,
        "cca_ridge": float(args.cca_ridge),
        "fit_before_clinical_labels": True,
        "full_primary_cohort_n": int(panel.selected_n),
        "expression_source": str(expr.resolve()),
        "expression_sha256": panel.source_sha256,
        "standardized_panel_hash": data.hash_array(panel.y),
        "scalar_edge_maps_hash": sem.maps_hash(maps),
        "min_empirical_projected_corr": float(audit.empirical_projected_corr.min()),
        "mean_empirical_projected_corr": float(audit.empirical_projected_corr.mean()),
        "median_empirical_projected_corr": float(audit.empirical_projected_corr.median()),
        "max_empirical_projected_corr": float(audit.empirical_projected_corr.max()),
        "q_identity_min_eigenvalue": min_eig,
        "gauge_invariance_audit": gauge,
        "cycle_orbit_size": 12,
        "cycle_pair_incidence": 6,
    }
    write_json(out / "scalar_edge_map_provenance.json", provenance)

    print("\nSCALAR EDGE-MAP VERIFICATION COMPLETE")
    print("-------------------------------------")
    print(f"full cohort n       : {panel.selected_n}")
    print("edge dimension      : 1")
    print(f"CCA ridge           : {args.cca_ridge:g}")
    print(f"map hash            : {provenance['scalar_edge_maps_hash'][:16]}...")
    print(
        "projected corr       : "
        f"min={provenance['min_empirical_projected_corr']:.3f}, "
        f"mean={provenance['mean_empirical_projected_corr']:.3f}, "
        f"median={provenance['median_empirical_projected_corr']:.3f}, "
        f"max={provenance['max_empirical_projected_corr']:.3f}"
    )
    print(f"min eig Q(I)        : {min_eig:.6g}")
    print(f"gauge rel. error    : {gauge['relative_error']:.3e}")
    print(f"outputs             : {out}")


def parser():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--output-dir",
        default="results/experiment_C/scalar_edge_maps",
    )
    p.add_argument("--expression-path", default=None)
    p.add_argument("--cca-ridge", type=float, default=0.05)
    p.add_argument("--no-ssl-verify", action="store_true")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
