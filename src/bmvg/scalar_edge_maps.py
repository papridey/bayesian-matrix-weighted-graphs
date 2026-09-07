#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Label-blind one-dimensional node-to-edge maps for Experiment C.

For each module pair e=(i,j), regularized two-view CCA is fit on the full
primary-tumor cohort. Only the leading shared direction is retained:

    s_{e,i} = a_{e,i}^T y_i,
    s_{e,j} = a_{e,j}^T y_j,

and the graph discrepancy is
    delta_e(y) = s_{e,i} - s_{e,j}.

The maps are fitted before ER labels are loaded and are frozen for all
subsequent K5/cycle/context analyses.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

import gene_module_conemala_core as core

Array=np.ndarray
Edge=Tuple[int,int]

@dataclass(frozen=True)
class ScalarEdgeMap:
    edge: Edge
    a_left: Array    # shape (3,)
    a_right: Array   # shape (3,)
    regularized_canonical_corr: float
    empirical_projected_corr: float
    pooled_prescale_sd: float


def module_slice(node:int)->slice:
    node=int(node)
    name=core.MODULE_NAMES[node]
    if len(core.MODULES[name])!=3:
        raise RuntimeError("Current TCGA panel expects three genes per module.")
    return slice(3*node,3*(node+1))


def _sym(a:Array)->Array:
    a=np.asarray(a,float)
    return 0.5*(a+a.T)


def _inv_sqrt_spd(a:Array,floor:float=1e-10)->Array:
    vals,vecs=np.linalg.eigh(_sym(a))
    vals=np.maximum(vals,floor)
    return _sym((vecs*(1.0/np.sqrt(vals)))@vecs.T)


def _corr(x:Array,y:Array)->float:
    if np.std(x,ddof=1)<=1e-14 or np.std(y,ddof=1)<=1e-14:
        return float("nan")
    return float(np.corrcoef(x,y)[0,1])


def fit_pair_map(
    y_full:Array,
    edge:Edge,
    ridge:float=0.05,
)->ScalarEdgeMap:
    if ridge<=0: raise ValueError("ridge must be positive")
    i,j=sorted(map(int,edge))
    x=np.asarray(y_full[:,module_slice(i)],float)
    z=np.asarray(y_full[:,module_slice(j)],float)
    x=x-x.mean(0,keepdims=True)
    z=z-z.mean(0,keepdims=True)
    n=x.shape[0]

    sxx=_sym(x.T@x/(n-1))+ridge*np.eye(3)
    szz=_sym(z.T@z/(n-1))+ridge*np.eye(3)
    sxz=x.T@z/(n-1)
    wx=_inv_sqrt_spd(sxx)
    wz=_inv_sqrt_spd(szz)

    u,sing,vt=np.linalg.svd(wx@sxz@wz,full_matrices=False)
    a=wx@u[:,0]
    b=wz@vt.T[:,0]

    sx=x@a
    sz=z@b
    c=_corr(sx,sz)
    if np.isfinite(c) and c<0:
        b=-b; sz=-sz; c=-c

    pooled=np.sqrt(max(0.5*(np.var(sx,ddof=1)+np.var(sz,ddof=1)),1e-12))
    a=a/pooled
    b=b/pooled

    return ScalarEdgeMap(
        edge=(i,j),
        a_left=np.asarray(a,float),
        a_right=np.asarray(b,float),
        regularized_canonical_corr=float(sing[0]),
        empirical_projected_corr=float(c),
        pooled_prescale_sd=float(pooled),
    )


def fit_all_maps(y_full:Array,edges:Sequence[Edge],ridge:float=0.05)->Dict[Edge,ScalarEdgeMap]:
    out={}
    for i,j in edges:
        e=tuple(sorted((int(i),int(j))))
        out[e]=fit_pair_map(y_full,e,ridge=ridge)
    return out


def build_edge_lift(edge_map:ScalarEdgeMap,p:int=15)->Array:
    """Return b_e in R^{p x 1} with b_e^T y = a_i^T y_i - a_j^T y_j."""
    i,j=edge_map.edge
    b=np.zeros((int(p),1),float)
    b[module_slice(i),0]=edge_map.a_left
    b[module_slice(j),0]=-edge_map.a_right
    return b


def build_edge_lifts(
    maps:Mapping[Edge,ScalarEdgeMap],
    edges:Sequence[Edge],
    p:int=15,
)->Tuple[Array,...]:
    out=[]
    for i,j in edges:
        e=tuple(sorted((int(i),int(j))))
        out.append(build_edge_lift(maps[e],p=p))
    return tuple(out)


def maps_hash(maps:Mapping[Edge,ScalarEdgeMap])->str:
    h=hashlib.sha256()
    for e in sorted(maps):
        m=maps[e]
        h.update(np.asarray(e,np.int64).tobytes())
        h.update(np.ascontiguousarray(m.a_left,np.float64).tobytes())
        h.update(np.ascontiguousarray(m.a_right,np.float64).tobytes())
        h.update(np.asarray([
            m.regularized_canonical_corr,
            m.empirical_projected_corr,
            m.pooled_prescale_sd,
        ],np.float64).tobytes())
    return h.hexdigest()


def audit_table(maps:Mapping[Edge,ScalarEdgeMap])->pd.DataFrame:
    rows=[]
    for e in sorted(maps):
        m=maps[e]
        rows.append({
            "node_i":e[0],"node_j":e[1],
            "module_i":core.MODULE_NAMES[e[0]],
            "module_j":core.MODULE_NAMES[e[1]],
            "regularized_canonical_corr":m.regularized_canonical_corr,
            "empirical_projected_corr":m.empirical_projected_corr,
            "pooled_prescale_sd":m.pooled_prescale_sd,
        })
    return pd.DataFrame(rows)


def loading_table(maps:Mapping[Edge,ScalarEdgeMap])->pd.DataFrame:
    rows=[]
    for e in sorted(maps):
        m=maps[e]
        gi=core.MODULES[core.MODULE_NAMES[e[0]]]
        gj=core.MODULES[core.MODULE_NAMES[e[1]]]
        for gene,val in zip(gi,m.a_left):
            rows.append({
                "node_i":e[0],"node_j":e[1],"module":core.MODULE_NAMES[e[0]],
                "endpoint":"left","gene":gene,"loading":float(val),
            })
        for gene,val in zip(gj,m.a_right):
            rows.append({
                "node_i":e[0],"node_j":e[1],"module":core.MODULE_NAMES[e[1]],
                "endpoint":"right","gene":gene,"loading":float(val),
            })
    return pd.DataFrame(rows)


def save_maps(path:Path,maps:Mapping[Edge,ScalarEdgeMap])->None:
    ordered=[maps[e] for e in sorted(maps)]
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(
        path,
        edges=np.asarray([m.edge for m in ordered],int),
        a_left=np.stack([m.a_left for m in ordered]),
        a_right=np.stack([m.a_right for m in ordered]),
        regularized_canonical_corr=np.asarray([m.regularized_canonical_corr for m in ordered]),
        empirical_projected_corr=np.asarray([m.empirical_projected_corr for m in ordered]),
        pooled_prescale_sd=np.asarray([m.pooled_prescale_sd for m in ordered]),
    )


def load_maps(path:Path)->Dict[Edge,ScalarEdgeMap]:
    z=np.load(Path(path))
    out={}
    for k,pair in enumerate(np.asarray(z["edges"],int)):
        e=(int(pair[0]),int(pair[1]))
        out[e]=ScalarEdgeMap(
            edge=e,
            a_left=np.asarray(z["a_left"][k],float),
            a_right=np.asarray(z["a_right"][k],float),
            regularized_canonical_corr=float(z["regularized_canonical_corr"][k]),
            empirical_projected_corr=float(z["empirical_projected_corr"][k]),
            pooled_prescale_sd=float(z["pooled_prescale_sd"][k]),
        )
    return out


def gauge_invariance_audit(y:Array,edge_map:ScalarEdgeMap,seed:int=17)->dict:
    """
    In r=1 the edge-coordinate basis change is multiplication by nonzero c:
      a_i' = c a_i, a_j' = c a_j, w' = w/c^2.
    The edge energy must be invariant.
    """
    rng=np.random.default_rng(seed)
    i,j=edge_map.edge
    yi=np.asarray(y[0,module_slice(i)],float)
    yj=np.asarray(y[0,module_slice(j)],float)
    delta=float(edge_map.a_left@yi-edge_map.a_right@yj)
    w=float(np.exp(rng.normal()))
    c=float(np.exp(rng.normal()))
    delta_p=c*delta
    w_p=w/(c*c)
    e0=w*delta*delta
    e1=w_p*delta_p*delta_p
    return {
        "energy_original":float(e0),
        "energy_transformed":float(e1),
        "relative_error":float(abs(e0-e1)/max(abs(e0),1e-15)),
    }
