#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
K5 centering sensitivity for the r=1 Experiment C.

Primary analysis: common full-cohort gene normalization.
Sensitivity: after that common scaling, subtract ER-specific means but do not
rescale and do not refit the frozen label-blind scalar edge maps.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd

def find_repo_root(start:Path)->Path:
    for c in (start.resolve(),*start.resolve().parents):
        if (c/"src"/"gene_module_conemala_core.py").exists(): return c
    raise FileNotFoundError("repository root not found")

try: START=Path(__file__).resolve().parent
except NameError: START=Path.cwd()
REPO_ROOT=find_repo_root(START)
for q in (REPO_ROOT/"src",REPO_ROOT/"experiments"/"tcga"):
    if str(q) not in sys.path: sys.path.insert(0,str(q))

import gene_module_conemala_core as core
import scalar_edge_maps as sem
import scaffold_orbits as scaff
import run_experiment_C_scalar_k5_er as K5

def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8") as f: json.dump(K5.safe(obj),f,indent=2,sort_keys=True)

def run(args):
    cfg=K5.make_config(args.profile,args.seed)
    primary=(REPO_ROOT/(args.primary_output_dir or f"results/experiment_C/scalar_k5_er_{args.profile}")).resolve()
    out=(REPO_ROOT/(args.output_dir or f"results/experiment_C/scalar_k5_centering_{args.profile}")).resolve()
    primary.mkdir(parents=True,exist_ok=True); out.mkdir(parents=True,exist_ok=True)

    panel,maps,map_dir=K5.prepare_maps(args)
    assignments,clinical_meta=K5.load_er(panel,args)
    neg_idx=assignments.loc[assignments.er_context=="ER-negative","row_index"].to_numpy(int)
    pos_idx=assignments.loc[assignments.er_context=="ER-positive","row_index"].to_numpy(int)
    if len(neg_idx)<args.minimum_context_n or len(pos_idx)<args.minimum_context_n:
        raise RuntimeError(f"Insufficient ER groups: ER-={len(neg_idx)}, ER+={len(pos_idx)}")

    yneg=panel.y[neg_idx]; ypos=panel.y[pos_idx]
    yneg_c=yneg-yneg.mean(0,keepdims=True)
    ypos_c=ypos-ypos.mean(0,keepdims=True)
    edges=scaff.complete_graph_edges(core.M)

    pneg=K5.fit_context("er_negative",yneg,edges,maps,primary,cfg,args.force_primary,"common")
    ppos=K5.fit_context("er_positive",ypos,edges,maps,primary,cfg,args.force_primary,"common")
    primary_df=K5.compare(pneg,ppos,cfg.comparison_draws,args.seed+201)

    cneg=K5.fit_context("er_negative_centered",yneg_c,edges,maps,out,cfg,args.force,"within_context")
    cpos=K5.fit_context("er_positive_centered",ypos_c,edges,maps,out,cfg,args.force,"within_context")
    centered_df=K5.compare(cneg,cpos,cfg.comparison_draws,args.seed+202)

    primary_df.to_csv(out/"primary_edgewise.csv",index=False)
    centered_df.to_csv(out/"centered_edgewise.csv",index=False)
    merged=primary_df[["edge","posterior_mean_airm","signed_log_ratio_eta","edge_rank_within_graph"]].rename(columns={
        "posterior_mean_airm":"primary_airm","signed_log_ratio_eta":"primary_eta","edge_rank_within_graph":"primary_rank"
    }).merge(
        centered_df[["edge","posterior_mean_airm","signed_log_ratio_eta","edge_rank_within_graph"]].rename(columns={
            "posterior_mean_airm":"centered_airm","signed_log_ratio_eta":"centered_eta","edge_rank_within_graph":"centered_rank"
        }),
        on="edge",validate="one_to_one"
    )
    merged["retained_fraction"]=merged.centered_airm/merged.primary_airm.replace(0,np.nan)
    merged["retained_percent"]=100*merged.retained_fraction
    merged["same_eta_sign"]=(np.sign(merged.primary_eta)==np.sign(merged.centered_eta))
    merged=merged.sort_values("primary_rank").reset_index(drop=True)
    merged.to_csv(out/"centering_edgewise.csv",index=False)

    primary_mean=float(primary_df.posterior_mean_airm.mean())
    centered_mean=float(centered_df.posterior_mean_airm.mean())
    summary=pd.DataFrame([{
        "contrast":"ER-negative--ER-positive",
        "primary_mean_edge_airm":primary_mean,
        "centered_mean_edge_airm":centered_mean,
        "retained_fraction":centered_mean/primary_mean,
        "retained_percent":100*centered_mean/primary_mean,
        "fraction_edges_same_eta_sign":float(merged.same_eta_sign.mean()),
        "primary_diagnostics_pass_both":bool(pneg.pass_gate and ppos.pass_gate),
        "centered_diagnostics_pass_both":bool(cneg.pass_gate and cpos.pass_gate),
    }])
    summary.to_csv(out/"centering_summary.csv",index=False)
    write_json(out/"experiment_summary.json",{
        "build":"Experiment_C_r1_scalar_centering_v1",
        "profile":args.profile,
        "scalar_edge_maps_hash":sem.maps_hash(maps),
        "same_frozen_maps_primary_and_centered":True,
        "primary":"common full-cohort gene centering/scaling",
        "sensitivity":"subtract ER-specific gene means after common scaling; no rescaling",
        "clinical_loaded_after_maps_frozen":True,
        "clinical_metadata":clinical_meta,
        "retained_fraction":centered_mean/primary_mean,
    })
    print("\nCENTERING SUMMARY")
    print(summary.to_string(index=False))
    print(f"\noutputs: {out}")

def parser():
    p=argparse.ArgumentParser()
    p.add_argument("--profile",choices=("smoke","pilot","paper"),default="paper")
    p.add_argument("--primary-output-dir",default=None); p.add_argument("--output-dir",default=None)
    p.add_argument("--edge-map-dir",default="results/experiment_C/scalar_edge_maps")
    p.add_argument("--expression-path",default=None); p.add_argument("--clinical-path",default=None)
    p.add_argument("--cca-ridge",type=float,default=0.05)
    p.add_argument("--minimum-context-n",type=int,default=60)
    p.add_argument("--seed",type=int,default=810001)
    p.add_argument("--force",action="store_true"); p.add_argument("--force-primary",action="store_true")
    p.add_argument("--no-ssl-verify",action="store_true")
    return p

if __name__=="__main__":
    run(parser().parse_args())
