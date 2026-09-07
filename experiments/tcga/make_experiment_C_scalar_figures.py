#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Publication figures for r=1 Experiment C.

Saves vector PDF, 600-dpi PNG, and pickled Matplotlib .fig files.
"""
from __future__ import annotations
import argparse, pickle
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

BASE_FONT=20
TITLE_FONT=22
LABEL_FONT=20
TICK_FONT=20
LEGEND_FONT=18
plt.rcParams.update({
    "font.size":BASE_FONT,
    "axes.titlesize":TITLE_FONT,
    "axes.labelsize":LABEL_FONT,
    "xtick.labelsize":TICK_FONT,
    "ytick.labelsize":TICK_FONT,
    "legend.fontsize":LEGEND_FONT,
    "pdf.fonttype":42,
    "ps.fonttype":42,
})

def find_repo_root(start:Path)->Path:
    for c in (start.resolve(),*start.resolve().parents):
        if (c/"src"/"gene_module_conemala_core.py").exists(): return c
    raise FileNotFoundError("repository root not found")
try: START=Path(__file__).resolve().parent
except NameError: START=Path.cwd()
REPO_ROOT=find_repo_root(START)

def save(fig,out,stem):
    out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/f"{stem}.pdf",bbox_inches="tight")
    fig.savefig(out/f"{stem}.png",dpi=600,bbox_inches="tight")
    with (out/f"{stem}.fig").open("wb") as f: pickle.dump(fig,f)
    plt.close(fig)

def short(s):
    return (str(s).replace("Structural/EMT","Struct./EMT")
                  .replace("Signalling","Signal.")
                  .replace("Epigenetic","Epigen.")
                  .replace("Metabolic","Metab."))

def map_audit(map_dir,out):
    path=map_dir/"scalar_edge_map_audit.csv"
    if not path.exists(): print("[skip]",path); return
    df=pd.read_csv(path).sort_values("empirical_projected_corr")
    fig,ax=plt.subplots(figsize=(9.5,6.4))
    y=np.arange(len(df))
    ax.barh(y,df.empirical_projected_corr)
    ax.set_yticks(y); ax.set_yticklabels([short(f"{a}--{b}") for a,b in zip(df.module_i,df.module_j)])
    ax.set_xlabel("Empirical correlation of leading shared edge coordinate")
    ax.set_title("Label-blind pairwise edge-map audit")
    ax.grid(axis="x",alpha=.25)
    fig.tight_layout()
    save(fig,out,"figC1_scalar_edge_map_audit")

def topology(cycle_dir,k5_dir,out):
    cpath=cycle_dir/"recurring_edge_summary.csv"
    kpath=k5_dir/"edgewise_reconfiguration_k5.csv"
    if not cpath.exists() or not kpath.exists():
        print("[skip topology]"); return
    cyc=pd.read_csv(cpath)
    k5=pd.read_csv(kpath)[["edge","posterior_mean_airm"]].rename(columns={"posterior_mean_airm":"k5_airm"})
    df=cyc.merge(k5,on="edge",validate="one_to_one").sort_values("airm_mean_across_cycles",ascending=False)
    x=np.arange(len(df))
    fig,ax=plt.subplots(figsize=(12.8,6.4))
    ax.errorbar(x,df.airm_mean_across_cycles,yerr=df.airm_sd_across_cycles.fillna(0),
                fmt="o",capsize=4,linewidth=1.8,markersize=7,label="12-cycle mean ± SD")
    ax.scatter(x,df.k5_airm,marker="D",s=60,label="K5")
    ax.set_xticks(x); ax.set_xticklabels([short(v) for v in df.edge],rotation=48,ha="right")
    ax.set_ylabel(r"ER$-$ vs ER$+$ scalar-edge AIRM")
    ax.set_title("Topology robustness with one frozen shared coordinate per module pair")
    ax.grid(axis="y",alpha=.25); ax.legend(frameon=False)
    fig.subplots_adjust(bottom=.30)
    save(fig,out,"figC2_scalar_topology_robustness")

def signed_eta(k5_dir,out):
    path=k5_dir/"edgewise_reconfiguration_k5.csv"
    if not path.exists(): print("[skip eta]",path); return
    df=pd.read_csv(path).sort_values("signed_log_ratio_eta")
    fig,ax=plt.subplots(figsize=(10.5,7.2))
    y=np.arange(len(df))
    x=df.signed_log_ratio_eta.to_numpy()
    lo=df.eta_draw_q05.to_numpy(); hi=df.eta_draw_q95.to_numpy()
    ax.errorbar(x,y,xerr=np.vstack([x-lo,hi-x]),fmt="o",capsize=4,elinewidth=1.7,markersize=7)
    ax.axvline(0,linewidth=1.2)
    ax.set_yticks(y); ax.set_yticklabels([short(v) for v in df.edge])
    ax.set_xlabel(r"Signed deformation $\eta_e=\log(\bar w_e^{ER+}/\bar w_e^{ER-})$")
    ax.set_title("ER-associated strengthening and weakening on K5")
    ax.grid(axis="x",alpha=.25)
    fig.subplots_adjust(left=.31,right=.97,top=.90,bottom=.12)
    save(fig,out,"figC3_scalar_signed_eta")

def centering(center_dir,out):
    path=center_dir/"centering_edgewise.csv"
    if not path.exists(): print("[skip centering]",path); return
    df=pd.read_csv(path).sort_values("primary_rank")
    x=np.arange(len(df))
    fig,ax=plt.subplots(figsize=(12.5,6.3))
    ax.plot(x,df.primary_airm,marker="o",linewidth=2,label="Primary")
    ax.plot(x,df.centered_airm,marker="s",linewidth=2,label="ER means removed")
    ax.set_xticks(x); ax.set_xticklabels([short(v) for v in df.edge],rotation=48,ha="right")
    ax.set_ylabel("Scalar-edge AIRM")
    ax.set_title("Mean-removal sensitivity under the same frozen edge maps")
    ax.grid(axis="y",alpha=.25); ax.legend(frameon=False)
    fig.subplots_adjust(bottom=.30)
    save(fig,out,"figC4_scalar_centering")

def run(args):
    map_dir=(REPO_ROOT/args.edge_map_dir).resolve()
    k5_dir=(REPO_ROOT/args.k5_dir).resolve()
    cycle_dir=(REPO_ROOT/args.cycle_dir).resolve()
    center_dir=(REPO_ROOT/args.center_dir).resolve()
    out=(REPO_ROOT/args.output_dir).resolve()
    map_audit(map_dir,out); topology(cycle_dir,k5_dir,out); signed_eta(k5_dir,out); centering(center_dir,out)
    print(f"[figures] {out}")

def parser():
    p=argparse.ArgumentParser()
    p.add_argument("--edge-map-dir",default="results/experiment_C/scalar_edge_maps")
    p.add_argument("--k5-dir",default="results/experiment_C/scalar_k5_er_paper")
    p.add_argument("--cycle-dir",default="results/experiment_C/scalar_topology_cycles_pilot")
    p.add_argument("--center-dir",default="results/experiment_C/scalar_k5_centering_paper")
    p.add_argument("--output-dir",default="results/experiment_C/figures")
    return p

if __name__=="__main__":
    run(parser().parse_args())
