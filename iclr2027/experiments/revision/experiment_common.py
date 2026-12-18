"""Shared helpers for independent BMWG rebuttal experiments."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.linalg import eigh
import gene_module_conemala_core as core

BASE_NAME='condition_C0_baseline'

def find_root(s):
    root=Path(s).expanduser().resolve()
    if not root.is_dir(): raise FileNotFoundError(f'Controlled experiment root not found: {root}')
    if not list(root.glob('seed_*/n_*/condition_*/truth_and_data.npz')):
        raise FileNotFoundError(f'No datasets beneath {root}/seed_*/n_*/condition_*/truth_and_data.npz')
    return root

def cases(root, seeds, ns, families, effects):
    """Produce matched baseline + candidate pairs, no unknown generated data."""
    seen=set()
    for seed in seeds:
        for n in ns:
            parent=root/f'seed_{seed}'/f'n_{n}'
            base=parent/BASE_NAME/'truth_and_data.npz'
            if not base.exists(): continue
            for fam in families:
                for effect in effects:
                    tag=f'{effect:.2f}'.replace('.','p')
                    target=parent/f'condition_{fam}_D{tag}'/'truth_and_data.npz'
                    if target.exists():
                        key=(seed,n,fam,effect)
                        if key not in seen: yield key,base,target
                        seen.add(key)

def read_data(path):
    with np.load(path,allow_pickle=False) as z:
        y=np.array(z['Y'],dtype=float); w=np.array(z['W_true'],dtype=float); q=np.array(z['Q_true'],dtype=float)
    return y,w,q

def posterior(y,nu,rho):
    return core.GeneModulePosterior(y, edges=core.MODULE_EDGES,m=core.M,d=core.D,rho=rho,nu=nu,psi=np.eye(core.D)/nu)

def airm(a,b): return core.airm_distance(a,b)

def measure(w0,w1,t0,t1,q0,q1,rho,changed_edge=None):
    qhat0=core.precision_from_weights(w0,core.make_edge_operators(core.MODULE_EDGES,core.M,core.D),rho)
    qhat1=core.precision_from_weights(w1,core.make_edge_operators(core.MODULE_EDGES,core.M,core.D),rho)
    dtrue=t1-t0; dhat=w1-w0
    err=lambda a,b:float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-12))
    extra={}
    if changed_edge is not None:
        e=changed_edge
        extra={'changed_edge_index':e, 'changed_edge_candidate_error':err(w1[e],t1[e]),
               'changed_edge_deformation_error': err(dhat[e], dtrue[e]),
               'changed_edge_airm':airm(w0[e],w1[e]),
               'true_changed_edge_airm':airm(t0[e],t1[e])}
    return {
      **extra,
      'candidate_edge_error':err(w1,t1),
      'changed_edge_error_mean':float(np.mean([err(w1[e],t1[e]) for e in range(core.E)])),
      'all_edges_deformation_error': err(dhat, dtrue),
      'precision_candidate_error':err(qhat1,q1),
      'precision_change_error':err(qhat1-qhat0,q1-q0),
      'mean_edge_airm':float(np.mean([airm(w0[e],w1[e]) for e in range(core.E)])),
      'true_mean_edge_airm':float(np.mean([airm(t0[e],t1[e]) for e in range(core.E)])),
    }

def save_records(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(path,index=False)

def dump_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,default=str))

def parse_ints(s): return [int(v.strip()) for v in s.split(',') if v.strip()]
def parse_floats(s): return [float(v.strip()) for v in s.split(',') if v.strip()]
def parse_strings(s): return [v.strip() for v in s.split(',') if v.strip()]
