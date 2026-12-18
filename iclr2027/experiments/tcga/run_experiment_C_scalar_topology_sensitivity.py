#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""All 12 C5 scaffold fits using the SAME frozen r=1 edge maps."""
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
import scaffold_orbits as scaff
import scalar_edge_maps as sem
import run_experiment_C_scalar_k5_er as K5

def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8") as f: json.dump(K5.safe(obj),f,indent=2,sort_keys=True)

def run(args):
    cfg=K5.make_config(args.profile,args.seed)
    out=(REPO_ROOT/(args.output_dir or f"results/experiment_C/scalar_topology_cycles_{args.profile}")).resolve()
    out.mkdir(parents=True,exist_ok=True)

    panel,maps,map_dir=K5.prepare_maps(args)
    assignments,clinical_meta=K5.load_er(panel,args)
    neg_idx=assignments.loc[assignments.er_context=="ER-negative","row_index"].to_numpy(int)
    pos_idx=assignments.loc[assignments.er_context=="ER-positive","row_index"].to_numpy(int)
    if len(neg_idx)<args.minimum_context_n or len(pos_idx)<args.minimum_context_n:
        raise RuntimeError(f"Insufficient ER groups: ER-={len(neg_idx)}, ER+={len(pos_idx)}")
    yneg=panel.y[neg_idx]; ypos=panel.y[pos_idx]

    cycles=scaff.all_labeled_cycles(core.M)
    scaff.cycle_definition_table(core.MODULE_NAMES).to_csv(out/"cycle_definitions.csv",index=False)
    scaff.audit_five_cycle_balance().to_csv(out/"five_cycle_pair_incidence.csv",index=False)

    cycle_rows=[]; edge_frames=[]; diag_frames=[]
    for cid,edges in enumerate(cycles,1):
        print("\n"+"="*90)
        print(f"CYCLE {cid:02d}/12: "+" ; ".join(K5.edge_label(e) for e in edges))
        print("="*90)
        root=out/f"cycle_{cid:02d}"
        neg=K5.fit_context("er_negative",yneg,edges,maps,root,cfg,args.force,"common")
        pos=K5.fit_context("er_positive",ypos,edges,maps,root,cfg,args.force,"common")
        df=K5.compare(neg,pos,cfg.comparison_draws,args.seed+1000+cid)
        df.insert(0,"cycle_id",cid)
        edge_frames.append(df)
        for fit in (neg,pos):
            d=fit.diagnostics.copy()
            d.insert(0,"context",fit.name); d.insert(0,"cycle_id",cid)
            diag_frames.append(d)
        cycle_rows.append({
            "cycle_id":cid,
            "mean_edge_airm":float(df.posterior_mean_airm.mean()),
            "median_edge_airm":float(df.posterior_mean_airm.median()),
            "max_edge_airm":float(df.posterior_mean_airm.max()),
            "largest_edge":str(df.iloc[0].edge),
            "largest_edge_eta":float(df.iloc[0].signed_log_ratio_eta),
            "negative_diagnostics_pass":neg.pass_gate,
            "positive_diagnostics_pass":pos.pass_gate,
            "both_diagnostics_pass":bool(neg.pass_gate and pos.pass_gate),
        })

    cycle_df=pd.DataFrame(cycle_rows)
    edge_all=pd.concat(edge_frames,ignore_index=True)
    diag_all=pd.concat(diag_frames,ignore_index=True)
    cycle_df.to_csv(out/"cycle_summary.csv",index=False)
    edge_all.to_csv(out/"edgewise_reconfiguration.csv",index=False)
    diag_all.to_csv(out/"sampler_diagnostics.csv",index=False)

    recurring=(
        edge_all.groupby(["node_i","node_j","edge"],as_index=False)
        .agg(
            n_cycles=("cycle_id","nunique"),
            airm_mean_across_cycles=("posterior_mean_airm","mean"),
            airm_sd_across_cycles=("posterior_mean_airm","std"),
            eta_mean_across_cycles=("signed_log_ratio_eta","mean"),
            eta_sd_across_cycles=("signed_log_ratio_eta","std"),
            fraction_strengthening=("signed_log_ratio_eta",lambda x:float(np.mean(np.asarray(x)>0))),
            mean_rank_across_cycles=("edge_rank_within_graph","mean"),
            times_ranked_largest=("edge_rank_within_graph",lambda x:int(np.sum(np.asarray(x)==1))),
        )
        .sort_values("airm_mean_across_cycles",ascending=False)
        .reset_index(drop=True)
    )
    recurring["rank_by_orbit_mean_airm"]=np.arange(1,len(recurring)+1)
    if not (recurring.n_cycles==6).all():
        raise RuntimeError("Every unordered module pair must appear in six cycles.")
    recurring.to_csv(out/"recurring_edge_summary.csv",index=False)

    # Compare with completed scalar K5 result when available.
    k5_path=REPO_ROOT/f"results/experiment_C/scalar_k5_er_{args.k5_profile}/edgewise_reconfiguration_k5.csv"
    if k5_path.exists():
        k5=pd.read_csv(k5_path)[["edge","posterior_mean_airm","signed_log_ratio_eta","edge_rank_within_graph"]].rename(columns={
            "posterior_mean_airm":"k5_airm","signed_log_ratio_eta":"k5_eta","edge_rank_within_graph":"k5_rank"
        })
        comp=recurring.merge(k5,on="edge",how="left",validate="one_to_one")
        comp.to_csv(out/"k5_vs_cycle_edge_comparison.csv",index=False)

    write_json(out/"experiment_summary.json",{
        "build":"Experiment_C_r1_scalar_C5_orbit_ER_v1",
        "profile":args.profile,"n_cycles":12,"edges_per_cycle":5,"pair_incidence":6,
        "er_negative_n":len(yneg),"er_positive_n":len(ypos),
        "scalar_edge_maps_hash":sem.maps_hash(maps),
        "same_frozen_map_reused_in_all_scaffolds":True,
        "clinical_loaded_after_maps_frozen":True,
        "clinical_metadata":clinical_meta,
        "n_cycles_passing_both_gates":int(cycle_df.both_diagnostics_pass.sum()),
    })
    print("\nORBIT SUMMARY")
    print(recurring[["edge","airm_mean_across_cycles","eta_mean_across_cycles","mean_rank_across_cycles","n_cycles"]].to_string(index=False))
    print(f"\noutputs: {out}")

def parser():
    p=argparse.ArgumentParser()
    p.add_argument("--profile",choices=("smoke","pilot","paper"),default="pilot")
    p.add_argument("--output-dir",default=None)
    p.add_argument("--edge-map-dir",default="results/experiment_C/scalar_edge_maps")
    p.add_argument("--expression-path",default=None); p.add_argument("--clinical-path",default=None)
    p.add_argument("--cca-ridge",type=float,default=0.05)
    p.add_argument("--minimum-context-n",type=int,default=60)
    p.add_argument("--seed",type=int,default=820001)
    p.add_argument("--k5-profile",choices=("smoke","pilot","paper"),default="paper")
    p.add_argument("--force",action="store_true"); p.add_argument("--no-ssl-verify",action="store_true")
    return p

if __name__=="__main__":
    run(parser().parse_args())
