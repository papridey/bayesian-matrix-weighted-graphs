"""Reconstruct the eight revision tables from archived numerical records.

This checks agreement at the manuscript's display precision, not independent
reproduction of the underlying simulations or correctness of the theory.
Run from iclr2027: python tests/verify_reported_tables.py
"""
from pathlib import Path
import sys
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results_rebuttal'
I=ROOT/'results/experiment_A/bmwg_isotropic_ablation/paper'
sys.path.insert(0,str(ROOT/'experiments/revision'))
from plot_bmwg_scalability import load_and_validate, aggregate

def check(label, actual, expected, decimals):
    a=np.asarray(actual,dtype=float); b=np.asarray(expected,dtype=float)
    np.testing.assert_allclose(a,b,rtol=0,atol=0.5*10**(-decimals)+1e-10)
    print(f'PASS {label}: {a.size} numerical entries at {decimals} decimal places')

def exact(label, condition):
    assert bool(condition),label
    print('PASS',label)

# Table 2.
m=pd.read_csv(R/'misspecification/paper/summary_map.csv')
p=pd.read_csv(R/'misspecification/paper/summary_posterior.csv')
scenarios=['S0_correct','S1_t10','S1_t5','S3_edge_mild','S3_edge_severe']
a=m[m.n==2000].set_index('scenario').loc[scenarios]
check('Table 2 MAP variability and coverage',a[['mc_var_over_fisher','cover90_wald_fisher','cover90_wald_sandwich']],[[.99,.90,.90],[1.36,.85,.90],[2.83,.69,.89],[1,.90,.90],[.96,.90,.90]],2)
check('Table 2 posterior coverage',p[p.n==2000].set_index('scenario').loc[['S0_correct','S1_t5','S3_edge_severe'],'cover90_credible'],[.91,.68,.91],2)

# Tables 4 and 5.
raw=load_and_validate(R/'scalability/paper/scaling_by_seed_all25.csv')
s=aggregate(raw)
exact('25 distinct scalability seed-size runs',len(raw)==25 and len(raw[['m','seed']].drop_duplicates())==25)
exact('all scalability gates; zero false positives',raw.basic_diagnostic_gate_pass.all() and raw.extended_diagnostic_gate_pass.all() and raw.unchanged_edges_false_positives.sum()==0 and raw.max_production_failure_rate.max()==0)
check('Table 4 time/ESS per second',s[['workflow_min_mean','workflow_min_sd','ess_per_sec_mean']],[[2.61,.01,175.07],[5.10,.04,68.93],[10.37,.12,25.09],[28.92,.20,6.52],[80.82,17.30,2.03]],2)
check('Table 4 worst Rhat',s.worst_rhat,[1.0021,1.0016,1.0026,1.0065,1.0064],4)
check('Table 4 minimum ESS',s.minimum_ess,[3072,1376,2517,974,656],0)
exact('Table 4/5 counts',list(s.localization_correct)==[5]*5 and list(s.unchanged_edge_opportunities)==[20,45,95,245,495] and list(s.scalar_parameters)==[30,60,120,300,600])
check('Table 5 evaluation/MH/geometry/detection',s[['eval_ms_mean','transition_ms_mean','geometry_pct_mean','lowest_detection_probability']],[[.178,.690,.168,.968],[.342,1.351,.166,.959],[.711,2.740,.166,.972],[2.553,7.527,.146,.980],[8.342,20.289,.107,.986]],3)

# Tables 10 and 11.
i=pd.read_csv(I/'BMWG_isotropic_ablation.csv')
exact('120 distinct isotropic conditions',len(i)==120 and len(i[['family','seed','n','effect']].drop_duplicates())==120)
cols=['bmwg_changed_edge_w1_rel_fro','isotropic_changed_edge_w1_rel_fro','bmwg_changed_edge_delta_w_rel_fro','isotropic_changed_edge_delta_w_rel_fro','edge_delta_isotropic_relative_gap']
check('Table 10 representation errors',i.groupby(['family','n'])[cols].mean(),[[.181,.582,.789,1.040,1],[.116,.585,.458,1.037,1],[.081,.582,.339,1.012,1],[.168,.696,.513,.888,.816],[.115,.699,.331,.903,.816],[.076,.698,.231,.906,.816]],3)
wins=i[cols[0]]<i[cols[1]]; dwins=i[cols[2]]<i[cols[3]]
exact('Table 11 matched wins',wins.sum()==120 and dwins.sum()==111 and dwins[i.n==200].sum()==31 and dwins[i.n>=500].sum()==80)

# Table 12.
x=pd.read_csv(R/'map_full_refined/per_condition.csv')
exact('120 matched MAP and posterior mean conditions, all MAP gates',len(x)==240 and len(x[['family','seed','n','effect','method']].drop_duplicates())==240 and (x[x.method=='BMWG_MAP'].map_optimization_pass==True).sum()==120)
cols=['changed_edge_candidate_error','changed_edge_deformation_error','all_edges_deformation_error']
check('Table 12 MAP and posterior mean',x.groupby(['family','n','method'])[cols].mean(),[[.183,.777,2.027],[.181,.789,2.064],[.117,.454,1.325],[.116,.458,1.336],[.082,.337,.979],[.081,.339,.983],[.177,.511,1.038],[.168,.513,1.049],[.118,.329,.644],[.115,.331,.649],[.077,.231,.460],[.076,.231,.462]],3)

# Table 13.
y=pd.read_csv(R/'prior_full/per_condition.csv')
exact('30 distinct prior combinations, all gates',len(y)==30 and len(y[['family','seed','nu']].drop_duplicates())==30 and y.both_gate_pass.all())
cols=['changed_edge_candidate_error','changed_edge_deformation_error','changed_edge_airm']
check('Table 13 prior sensitivity',y.groupby(['family','nu'])[cols].agg(['mean','std']),[[.105,.035,.424,.206,1.274,.353],[.105,.035,.420,.201,1.267,.350],[.105,.035,.396,.187,1.207,.310],[.127,.075,.237,.092,1.174,.286],[.130,.072,.239,.095,1.126,.237],[.153,.056,.249,.092,1.041,.192]],3)

# Table 14.
u=pd.read_csv(R/'prior_full/uncertainty_analysis/draw_distance_by_condition.csv')
exact('30 prior uncertainty datasets',len(u)==30 and len(u[['family','seed','nu']].drop_duplicates())==30)
g=u.groupby(['family','nu'])
v=pd.concat([g.posterior_mean_matrix_airm.mean(),g.draw_distance_median.agg(['mean','std']),g.draw_distance_90_width.agg(['mean','std'])],axis=1)
check('Table 14 prior uncertainty',v,[[1.274,1.364,.349,.674,.178],[1.267,1.354,.342,.673,.183],[1.207,1.290,.301,.605,.095],[1.174,1.351,.358,1.222,1.030],[1.126,1.283,.272,1.002,.618],[1.041,1.172,.202,.692,.156]],3)

# Provenance hashes in original run configurations.
c=hashlib.sha256((ROOT/'src/gene_module_conemala_core.py').read_bytes()).hexdigest()
d=hashlib.sha256((ROOT/'experiments/revision/run_bmwg_scalability.py').read_bytes()).hexdigest()
sc=json.loads((R/'scalability/paper/benchmark_config.json').read_text())
ms=json.loads((R/'misspecification/paper/run_config.json').read_text())
exact('original source hashes preserved',c==sc['core_sha256']==ms['core_sha256'] and d==sc['driver_sha256'])
print('All revision-table checks passed.')
