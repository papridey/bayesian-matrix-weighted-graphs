#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Balanced scaffold-orbit utilities for Experiment C."""
from __future__ import annotations
import itertools, math
from collections import Counter
from typing import Sequence, Tuple
import pandas as pd

Edge = Tuple[int,int]

def canonical_edge(i:int,j:int)->Edge:
    i,j=int(i),int(j)
    if i==j: raise ValueError("self-loop")
    return (i,j) if i<j else (j,i)

def complete_graph_edges(m:int=5)->Tuple[Edge,...]:
    return tuple(canonical_edge(i,j) for i,j in itertools.combinations(range(m),2))

def cycle_edges(order:Sequence[int])->Tuple[Edge,...]:
    order=tuple(map(int,order))
    return tuple(canonical_edge(order[k],order[(k+1)%len(order)]) for k in range(len(order)))

def all_labeled_cycles(m:int=5)->Tuple[Tuple[Edge,...],...]:
    if m<3: raise ValueError("m>=3 required")
    cycles=[]; seen=set()
    for tail in itertools.permutations(range(1,m)):
        order=(0,)+tail
        rev=(0,)+tuple(reversed(tail))
        if order>rev: continue
        edges=tuple(sorted(cycle_edges(order)))
        if edges not in seen:
            seen.add(edges); cycles.append(edges)
    cycles.sort()
    expected=math.factorial(m-1)//2
    if len(cycles)!=expected:
        raise RuntimeError(f"Expected {expected} cycles; found {len(cycles)}")
    return tuple(cycles)

def audit_five_cycle_balance()->pd.DataFrame:
    cycles=all_labeled_cycles(5)
    counts=Counter(e for c in cycles for e in c)
    rows=[{"node_i":e[0],"node_j":e[1],"n_cycles":counts[e]} for e in complete_graph_edges(5)]
    df=pd.DataFrame(rows)
    if len(cycles)!=12 or not (df.n_cycles==6).all():
        raise RuntimeError("C5 balance audit failed")
    return df

def cycle_definition_table(module_names:Sequence[str])->pd.DataFrame:
    rows=[]
    for cid,edges in enumerate(all_labeled_cycles(len(module_names)),1):
        rows.append({
            "cycle_id":cid,
            "edges":";".join(f"{module_names[i]}--{module_names[j]}" for i,j in edges)
        })
    return pd.DataFrame(rows)
