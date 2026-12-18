#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Primary rebuilt Experiment C: ER-negative versus ER-positive on K5 with one
label-blind shared coordinate per module pair.

Each edge parameter is a positive scalar w_e (internally a 1x1 SPD block).
AIRM reduces to |log(w_e^+/w_e^-)|, while the signed deformation
eta_e=log(w_e^+/w_e^-) records strengthening (>0) or weakening (<0).
"""
from __future__ import annotations

import argparse, hashlib, json, math, sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np, pandas as pd

def find_repo_root(start:Path)->Path:
    for c in (start.resolve(),*start.resolve().parents):
        if (c/"src"/"gene_module_conemala_core.py").exists():
            return c
    raise FileNotFoundError("repository root not found")

try: START=Path(__file__).resolve().parent
except NameError: START=Path.cwd()
REPO_ROOT=find_repo_root(START)
SRC=REPO_ROOT/"src"; TCGA=REPO_ROOT/"experiments"/"tcga"
for q in (SRC,TCGA):
    if str(q) not in sys.path: sys.path.insert(0,str(q))

import gene_module_conemala_core as core
import tcga_brca_data as data
import scalar_edge_maps as sem
import scalar_edge_conemala as sec
import scaffold_orbits as scaff

Array=np.ndarray
Edge=Tuple[int,int]

DISPLAY={"Structural":"Structural/EMT"}
def module_name(i:int)->str:
    name=str(core.MODULE_NAMES[int(i)])
    return DISPLAY.get(name,name)
def edge_label(e:Edge)->str:
    return f"{module_name(e[0])}--{module_name(e[1])}"

def safe(obj):
    if isinstance(obj,dict): return {str(k):safe(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)): return [safe(v) for v in obj]
    if isinstance(obj,np.ndarray): return obj.tolist()
    if isinstance(obj,np.generic): return obj.item()
    if isinstance(obj,Path): return str(obj)
    if isinstance(obj,float) and not math.isfinite(obj): return None
    return obj

def write_json(path:Path,obj)->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8") as f: json.dump(safe(obj),f,indent=2,sort_keys=True)

def read_json(path:Path):
    with path.open("r",encoding="utf-8") as f: return json.load(f)

def stable_seed(name:str,base:int)->int:
    h=hashlib.sha256(name.encode()).digest()
    return int((base+int.from_bytes(h[:4],"little"))%(2**31-1))

@dataclass(frozen=True)
class Config:
    profile:str
    n_chains:int
    burn_in:int
    retained:int
    thin:int
    pilot_burn:int
    pilot_retained:int
    pilot_attempts:int
    rhat_threshold:float
    min_ess_threshold:float
    comparison_draws:int
    rho:float=0.5
    nu:float=3.0
    psi_scale:float=1/3
    reference_n:int=1097
    reference_step:float=1.5e-3
    step_min:float=1e-4
    step_max:float=2e-2
    pilot_target_low:float=0.45
    pilot_target_high:float=0.80
    seed:int=810001
    def base_step(self,n:int)->float:
        return float(np.clip(self.reference_step*self.reference_n/max(int(n),1),self.step_min,self.step_max))

def make_config(profile:str,seed:int)->Config:
    if profile=="smoke":
        return Config(profile,2,80,120,2,25,25,3,2.0,5.0,100,seed=seed)
    if profile=="pilot":
        return Config(profile,4,1000,3000,5,100,80,7,1.05,400.0,2000,seed=seed)
    if profile=="paper":
        return Config(profile,4,2000,6000,5,140,100,9,1.03,800.0,4000,seed=seed)
    raise ValueError("profile must be smoke, pilot, or paper")

@dataclass
class Fit:
    name:str
    y:Array
    edges:Tuple[Edge,...]
    posterior:sec.ScalarMappedPosterior
    samples_by_chain:Array
    pooled:Array
    mean_weight:Array
    diagnostics:pd.DataFrame
    step:float
    pass_gate:bool

def prepare_maps(args):
    expr=data.ensure_expression_file(REPO_ROOT,args.expression_path,not args.no_ssl_verify)
    panel=data.load_primary_panel(expr)
    map_dir=(REPO_ROOT/args.edge_map_dir).resolve()
    map_dir.mkdir(parents=True,exist_ok=True)
    path=map_dir/"scalar_edge_maps.npz"
    edges=scaff.complete_graph_edges(core.M)
    if path.exists():
        maps=sem.load_maps(path)
        if set(maps)!=set(edges):
            raise RuntimeError("frozen map file does not contain exactly K5")
        print(f"[frozen scalar maps] {path}")
    else:
        maps=sem.fit_all_maps(panel.y,edges,ridge=args.cca_ridge)
        sem.save_maps(path,maps)
        sem.audit_table(maps).to_csv(map_dir/"scalar_edge_map_audit.csv",index=False)
        sem.loading_table(maps).to_csv(map_dir/"scalar_edge_map_loadings.csv",index=False)
        write_json(map_dir/"scalar_edge_map_provenance.json",{
            "build":"Experiment_C_r1_scalar_edge_maps_v1",
            "fit_before_clinical_labels":True,
            "cca_ridge":args.cca_ridge,
            "standardized_panel_hash":data.hash_array(panel.y),
            "scalar_edge_maps_hash":sem.maps_hash(maps),
        })
    prov=map_dir/"scalar_edge_map_provenance.json"
    if prov.exists():
        meta=read_json(prov)
        if meta.get("standardized_panel_hash") not in (None,data.hash_array(panel.y)):
            raise RuntimeError("frozen maps were fitted on a different panel")
        if meta.get("cca_ridge") is not None and not np.isclose(float(meta["cca_ridge"]),args.cca_ridge):
            raise RuntimeError("CCA ridge differs from frozen-map provenance")
    return panel,maps,map_dir

def load_er(panel,args):
    clinical=data.ensure_clinical_file(REPO_ROOT,args.clinical_path,not args.no_ssl_verify)
    assignments,meta=data.er_assignments(panel,clinical)
    return assignments,meta

def make_posterior(y,edges,maps,cfg):
    lifts=sem.build_edge_lifts(maps,edges,p=y.shape[1])
    return sec.ScalarMappedPosterior(
        y=y,edges=edges,edge_ops=lifts,
        rho=cfg.rho,nu=cfg.nu,psi=np.asarray([[cfg.psi_scale]],float)
    )

def pilot_step(posterior,cfg,name):
    h=cfg.base_step(posterior.n)
    rows=[]
    for attempt in range(cfg.pilot_attempts):
        acc=[]; fail=[]
        for c in range(2):
            rng=np.random.default_rng(stable_seed(f"{name}:pilot:init:{attempt}:{c}",cfg.seed))
            w0=core.dispersed_initial_weights(posterior,c,rng)
            r=core.run_conemala_chain(
                posterior,w0,cfg.pilot_burn,cfg.pilot_retained,1,h,
                stable_seed(f"{name}:pilot:chain:{attempt}:{c}",cfg.seed)
            )
            acc.append(r.acceptance); fail.append(r.numerical_failure_rate)
        am=float(np.mean(acc)); fm=float(np.mean(fail))
        rows.append({"attempt":attempt+1,"step":h,"acceptance":am,"failure":fm})
        print(f"  pilot {name} {attempt+1}: h={h:.7g}, acc={am:.3f}, fail={fm:.4f}")
        if fm>0.01 or am<cfg.pilot_target_low: h=max(cfg.step_min,0.65*h)
        elif am>cfg.pilot_target_high: h=min(cfg.step_max,1.3*h)
        else: break
    return float(h),rows

def signature(name,y,edges,maps,cfg,centering):
    return {
        "build":"Experiment_C_r1_scalar_K5_v1","context":name,
        "y_hash":data.hash_array(y),"edges":[list(e) for e in edges],
        "map_hash":sem.maps_hash(maps),"centering":centering,
        "profile":cfg.profile,"n_chains":cfg.n_chains,"burn_in":cfg.burn_in,
        "retained":cfg.retained,"thin":cfg.thin,"rho":cfg.rho,
        "nu":cfg.nu,"psi_scale":cfg.psi_scale,"seed":cfg.seed,
    }

def fit_context(name,y,edges,maps,out,cfg,force=False,centering="common")->Fit:
    edges=tuple(edges)
    posterior=make_posterior(y,edges,maps,cfg)
    folder=Path(out)/"contexts"/name
    folder.mkdir(parents=True,exist_ok=True)
    sig=signature(name,y,edges,maps,cfg,centering)
    sigp=folder/"run_signature.json"; npzp=folder/"posterior_samples.npz"
    sump=folder/"context_summary.json"; diagp=folder/"sampler_diagnostics.csv"
    if not force and all(x.exists() for x in (sigp,npzp,sump,diagp)):
        try:
            if read_json(sigp)==safe(sig):
                z=np.load(npzp)
                samples=np.asarray(z["samples_by_chain"],float)
                pooled=samples.reshape(-1,len(edges),1,1)
                summary=read_json(sump)
                print(f"[resume] {name}")
                return Fit(name,np.asarray(y),edges,posterior,samples,pooled,
                           np.asarray(z["mean_weight"],float),pd.read_csv(diagp),
                           float(summary["selected_step"]),bool(summary["diagnostics_pass"]))
        except Exception as exc:
            print(f"[resume ignored] {name}: {exc}")

    step,pilot=pilot_step(posterior,cfg,name)
    results=[]
    for c in range(cfg.n_chains):
        rng=np.random.default_rng(stable_seed(f"{name}:prod:init:{c}",cfg.seed))
        w0=core.dispersed_initial_weights(posterior,c,rng)
        r=core.run_conemala_chain(
            posterior,w0,cfg.burn_in,cfg.retained,cfg.thin,step,
            stable_seed(f"{name}:prod:chain:{c}",cfg.seed)
        )
        results.append(r)
        print(
            f"  {name} chain {c+1}/{cfg.n_chains}: burn={r.burn_acceptance:.3f}, "
            f"prod={r.acceptance:.3f}, fail={r.numerical_failure_rate:.4f}, "
            f"time={r.runtime_sec:.1f}s"
        )
    samples=np.stack([r.samples for r in results],axis=0)
    pooled=samples.reshape(-1,len(edges),1,1)
    mean_w=pooled.mean(0)
    diag=core.summarize_diagnostics(posterior,samples,results)
    max_rhat=float(diag.rank_split_rhat.max())
    min_ess=float(diag.ess.min())
    max_fail=float(max(r.numerical_failure_rate for r in results))
    gate=bool(
        np.isfinite(max_rhat) and np.isfinite(min_ess) and
        max_rhat<=cfg.rhat_threshold and min_ess>=cfg.min_ess_threshold and max_fail==0.0
    )
    np.savez_compressed(npzp,samples_by_chain=samples,mean_weight=mean_w)
    diag.to_csv(diagp,index=False)
    write_json(sigp,sig)
    write_json(folder/"pilot_step_selection.json",{"attempts":pilot,"selected_step":step})
    write_json(sump,{
        "context":name,"n_obs":len(y),"selected_step":step,
        "acceptance_by_chain":[r.acceptance for r in results],
        "burn_acceptance_by_chain":[r.burn_acceptance for r in results],
        "max_rank_split_rhat":max_rhat,"min_ess":min_ess,
        "max_numerical_failure_rate":max_fail,"diagnostics_pass":gate,
    })
    return Fit(name,np.asarray(y),edges,posterior,samples,pooled,mean_w,diag,step,gate)

def compare(neg:Fit,pos:Fit,draws:int,seed:int)->pd.DataFrame:
    if neg.edges!=pos.edges: raise ValueError("edge order mismatch")
    rng=np.random.default_rng(seed)
    n=min(draws,len(neg.pooled),len(pos.pooled))
    ia=rng.choice(len(neg.pooled),n,replace=False)
    ib=rng.choice(len(pos.pooled),n,replace=False)
    rows=[]
    for k,e in enumerate(neg.edges):
        a=float(neg.mean_weight[k,0,0]); b=float(pos.mean_weight[k,0,0])
        eta=float(np.log(b/a)); dist=abs(eta)
        eta_draw=np.log(pos.pooled[ib,k,0,0]/neg.pooled[ia,k,0,0])
        rows.append({
            "edge_index":k,"node_i":e[0],"node_j":e[1],"edge":edge_label(e),
            "mean_weight_er_negative":a,"mean_weight_er_positive":b,
            "signed_log_ratio_eta":eta,
            "direction":"strengthening" if eta>0 else ("weakening" if eta<0 else "no_change"),
            "posterior_mean_airm":dist,
            "eta_draw_mean":float(eta_draw.mean()),
            "eta_draw_q05":float(np.quantile(eta_draw,.05)),
            "eta_draw_q50":float(np.quantile(eta_draw,.50)),
            "eta_draw_q95":float(np.quantile(eta_draw,.95)),
            "eta_sign_certain_90pct":bool(
                np.quantile(eta_draw,.05)>0 or np.quantile(eta_draw,.95)<0
            ),
            "paired_draw_airm_mean":float(np.mean(np.abs(eta_draw))),
            "n_paired_draws":n,
        })
    df=pd.DataFrame(rows).sort_values("posterior_mean_airm",ascending=False).reset_index(drop=True)
    df["edge_rank_within_graph"]=np.arange(1,len(df)+1)
    return df

def run(args):
    cfg=make_config(args.profile,args.seed)
    out=(REPO_ROOT/(args.output_dir or f"results/experiment_C/scalar_k5_er_{args.profile}")).resolve()
    out.mkdir(parents=True,exist_ok=True)

    # Expression and edge maps first; no clinical labels.
    panel,maps,map_dir=prepare_maps(args)
    map_hash=sem.maps_hash(maps)

    # Only now clinical ER labels.
    assignments,clinical_meta=load_er(panel,args)
    assignments.to_csv(out/"er_patient_assignments.csv",index=False)
    neg_idx=assignments.loc[assignments.er_context=="ER-negative","row_index"].to_numpy(int)
    pos_idx=assignments.loc[assignments.er_context=="ER-positive","row_index"].to_numpy(int)
    if len(neg_idx)<args.minimum_context_n or len(pos_idx)<args.minimum_context_n:
        raise RuntimeError(f"Insufficient ER groups: ER-={len(neg_idx)}, ER+={len(pos_idx)}")
    print(f"[ER counts verified] ER-={len(neg_idx)}, ER+={len(pos_idx)}")

    yneg=panel.y[neg_idx]; ypos=panel.y[pos_idx]
    edges=scaff.complete_graph_edges(core.M)
    neg=fit_context("er_negative",yneg,edges,maps,out,cfg,args.force,"common")
    pos=fit_context("er_positive",ypos,edges,maps,out,cfg,args.force,"common")
    edge_df=compare(neg,pos,cfg.comparison_draws,args.seed+99)
    edge_df.to_csv(out/"edgewise_reconfiguration_k5.csv",index=False)

    diag=[]
    for f in (neg,pos):
        d=f.diagnostics.copy(); d.insert(0,"context",f.name); diag.append(d)
    pd.concat(diag,ignore_index=True).to_csv(out/"sampler_diagnostics_k5.csv",index=False)

    pd.DataFrame([{
        "contrast":"ER-negative--ER-positive",
        "n_er_negative":len(yneg),"n_er_positive":len(ypos),
        "edge_count":len(edges),"edge_dimension":1,
        "mean_edge_airm":float(edge_df.posterior_mean_airm.mean()),
        "median_edge_airm":float(edge_df.posterior_mean_airm.median()),
        "largest_edge":str(edge_df.iloc[0].edge),
        "largest_edge_airm":float(edge_df.iloc[0].posterior_mean_airm),
        "negative_diagnostics_pass":neg.pass_gate,
        "positive_diagnostics_pass":pos.pass_gate,
    }]).to_csv(out/"k5_summary.csv",index=False)

    write_json(out/"experiment_summary.json",{
        "build":"Experiment_C_r1_scalar_K5_ER_v1",
        "profile":args.profile,
        "model":"one label-blind CCA coordinate per module pair; positive scalar edge weight",
        "airm_scalar_formula":"abs(log(w_ER+ / w_ER-))",
        "signed_deformation_formula":"eta=log(w_ER+ / w_ER-)",
        "full_primary_cohort_n":panel.selected_n,
        "er_negative_n":len(yneg),"er_positive_n":len(ypos),
        "scalar_edge_maps_hash":map_hash,
        "edge_map_directory":str(map_dir),
        "clinical_loaded_after_maps_frozen":True,
        "clinical_metadata":clinical_meta,
        "mcmc":asdict(cfg),
        "diagnostics_pass_both":bool(neg.pass_gate and pos.pass_gate),
        "interpretation":"Associational; not causal gene-regulation inference.",
    })
    print("\nK5 SCALAR EDGE RANKING")
    print(edge_df[["edge_rank_within_graph","edge","posterior_mean_airm","signed_log_ratio_eta","direction"]].to_string(index=False))
    print(f"\noutputs: {out}")

def parser():
    p=argparse.ArgumentParser()
    p.add_argument("--profile",choices=("smoke","pilot","paper"),default="smoke")
    p.add_argument("--output-dir",default=None)
    p.add_argument("--edge-map-dir",default="results/experiment_C/scalar_edge_maps")
    p.add_argument("--expression-path",default=None)
    p.add_argument("--clinical-path",default=None)
    p.add_argument("--cca-ridge",type=float,default=0.05)
    p.add_argument("--minimum-context-n",type=int,default=60)
    p.add_argument("--seed",type=int,default=810001)
    p.add_argument("--force",action="store_true")
    p.add_argument("--no-ssl-verify",action="store_true")
    return p

if __name__=="__main__":
    run(parser().parse_args())
