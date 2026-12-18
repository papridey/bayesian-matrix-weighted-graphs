#!/usr/bin/env python3
"""Prior sensitivity for BMWG: independent Wishart(nu, I/nu), fixed mean I.

Uses the original exact ConeMALA code (vendored alongside this script).
Each fit has independent chains and a diagnostic gate; results with failed
convergence are labeled and should not be treated as scientific findings.
"""
import argparse
from pathlib import Path
import numpy as np
import gene_module_conemala_core as core
from experiment_common import (find_root,cases,read_data,posterior,measure,dump_json,
    save_records,parse_ints,parse_floats,parse_strings)

def fit(y,nu,rho,chains,burn,retained,thin,step,seed,save_samples,out):
    post=posterior(y,nu,rho)
    results=[]
    for c in range(chains):
        rng=np.random.default_rng(seed+1000*c)
        initial=core.dispersed_initial_weights(post,c,rng)
        r=core.run_conemala_chain(post,initial,burn,retained,thin,step,seed+50000*c)
        results.append(r)
        print(f'    chain {c+1}/{chains}: accept={r.acceptance:.3f} failure={r.numerical_failure_rate:.4f}',flush=True)
    samples=np.stack([r.samples for r in results])
    diag=core.summarize_diagnostics(post,samples,results)
    gate=bool(diag['rank_split_rhat'].max()<=1.05 and diag['ess'].min()>=400 and all(r.numerical_failure_rate==0 for r in results))
    out.mkdir(parents=True,exist_ok=True)
    diag.to_csv(out/'diagnostics.csv',index=False)
    if save_samples:np.savez_compressed(out/'posterior_samples.npz',samples_by_chain=samples)
    summary={'nu':nu,'psi_scale':1/nu,'prior_mean':'I','n':len(y),'max_rhat':float(diag['rank_split_rhat'].max()),'min_ess':float(diag['ess'].min()),'gate_pass':gate,'acceptances':[r.acceptance for r in results],'numerical_failure_rates':[r.numerical_failure_rate for r in results],'runtime_seconds_production':sum(r.runtime_sec for r in results)}
    dump_json(out/'fit_summary.json',summary)
    return np.mean(samples,axis=(0,1)),samples,summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',required=True);p.add_argument('--output-dir',default='results_rebuttal/prior')
    p.add_argument('--seeds',default='11');p.add_argument('--sample-sizes',default='500')
    p.add_argument('--families',default='sparse,orientation');p.add_argument('--effects',default='1.0')
    p.add_argument('--nus',default='4,5,10');p.add_argument('--rho',type=float,default=.5)
    p.add_argument('--chains',type=int,default=4);p.add_argument('--burn-in',type=int,default=4000)
    p.add_argument('--retained',type=int,default=12000);p.add_argument('--thin',type=int,default=10)
    p.add_argument('--step-size',type=float,default=.008,help='Validate mixing for each prior; do not assume this works across nus')
    p.add_argument('--save-samples',action='store_true');p.add_argument('--fail-on-gate',action='store_true')
    args=p.parse_args();root=find_root(args.data_root);out=Path(args.output_dir).resolve()
    if args.chains<2 or args.retained<4:raise ValueError('Need >=2 chains and >=4 retained draws')
    if args.burn_in<0 or args.thin<1 or args.step_size<=0:raise ValueError('Invalid chain budget')
    rows=[];fits={};found=0
    for (seed,n,fam,effect),f0,f1 in cases(root,parse_ints(args.seeds),parse_ints(args.sample_sizes),parse_strings(args.families),parse_floats(args.effects)):
        found+=1; y0,t0,q0=read_data(f0);y1,t1,q1=read_data(f1)
        for nu in parse_floats(args.nus):
            if nu<=core.D-1:raise ValueError('nu must exceed d-1')
            vals=[]
            for name,y in [('baseline',y0),(f'{fam}_D{effect:.2f}',y1)]:
                key=(seed,n,nu,name)
                if key not in fits:
                    dest=out/f'seed_{seed}'/f'n_{n}'/f'nu_{nu:g}'/name
                    stable_seed=seed*100000+n*100+round(nu*17)+ (0 if name=='baseline' else (1000 if fam=='sparse' else 2000)+round(effect*100))
                    fits[key]=fit(y,nu,args.rho,args.chains,args.burn_in,args.retained,args.thin,args.step_size,stable_seed,args.save_samples,dest)
                vals.append(fits[key])
            (w0,s0,d0),(w1,s1,d1)=vals
            row={'seed':seed,'n':n,'family':fam,'effect':effect,'nu':nu,'prior_mean':'I',
                 'both_gate_pass':bool(d0['gate_pass'] and d1['gate_pass']),
                 'baseline_max_rhat':d0['max_rhat'],'candidate_max_rhat':d1['max_rhat'],
                 'baseline_min_ess':d0['min_ess'],'candidate_min_ess':d1['min_ess'],
                 **measure(w0,w1,t0,t1,q0,q1,args.rho,changed_edge=(5 if fam=='sparse' else 4))}
            rows.append(row)
            save_records(out/'per_condition.csv',rows)
            print(f'[PRIOR] seed={seed} n={n} {fam} D={effect:.2f} nu={nu:g} gate={row["both_gate_pass"]}',flush=True)
            if args.fail_on_gate and not row['both_gate_pass']:raise RuntimeError(f'Diagnostic gate failed on {row}')
    if not found:raise SystemExit('No matching saved controlled datasets found')
    print(f'Wrote {out}/per_condition.csv ({len(rows)} condition-prior combinations)')
if __name__=='__main__':main()
