#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r=1 mapped-edge posterior for Experiment C.

Each frozen module pair has one label-blind shared edge coordinate. The edge
parameter is a positive scalar w_e, represented internally as a 1x1 SPD block
so the existing exact product-AIRM ConeMALA implementation can be reused
without altering the sampler.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple
import numpy as np

import gene_module_conemala_core as core

Array=np.ndarray
Edge=Tuple[int,int]

@dataclass
class PosteriorEvaluation:
    log_target_lebesgue: float
    phi_intrinsic: float
    score_lebesgue: Array
    grad_phi: Array
    q_matrix: Array
    logdet_q: float


class ScalarMappedPosterior:
    """
    Q(w)=rho I + sum_e b_e w_e b_e^T, w_e>0.

    Internally weights have shape (E,1,1). The prior is the d=1 Wishart family
    with nu=3 and Psi=1/3 by default, so E[w_e]=nu*Psi=1.
    """
    def __init__(
        self,
        y:Array,
        edges:Sequence[Edge],
        edge_ops:Sequence[Array],
        rho:float=0.5,
        nu:float=3.0,
        psi:Array|None=None,
    )->None:
        y=np.asarray(y,float)
        if y.ndim!=2:
            raise ValueError("y must be 2D")
        self.y=y
        self.n=int(y.shape[0])
        self.n_obs=self.n
        self.p=int(y.shape[1])
        self.edges=tuple((int(i),int(j)) for i,j in edges)
        self.edge_ops=tuple(np.asarray(b,float) for b in edge_ops)
        self.e_count=len(self.edges)
        self.d=1
        self.rho=float(rho)
        self.nu=float(nu)
        if self.nu<=0:
            raise ValueError("For d=1 Wishart, nu must be >0")
        self.psi=np.asarray([[1.0/3.0]],float) if psi is None else core.sym(np.asarray(psi,float))
        if self.psi.shape!=(1,1) or self.psi[0,0]<=0:
            raise ValueError("psi must be positive 1x1")
        self.psi_inv=core.spd_inverse(self.psi)
        self.volume_c=1.0  # (d+1)/2 at d=1
        if self.rho<=0: raise ValueError("rho must be positive")
        if len(self.edge_ops)!=self.e_count: raise ValueError("edge_ops mismatch")
        for b in self.edge_ops:
            if b.shape!=(self.p,1):
                raise ValueError(f"Each lift must have shape {(self.p,1)}, got {b.shape}")

        self.s=core.sym(y.T@y/self.n)
        self.bcat=np.concatenate(self.edge_ops,axis=1)
        self.bt_s_b=np.asarray([
            float(b.T@self.s@b) for b in self.edge_ops
        ])

    def assemble_q(self,w:Array)->Array:
        w=np.asarray(w,float)
        if w.shape!=(self.e_count,1,1):
            raise ValueError(f"Expected {(self.e_count,1,1)}, got {w.shape}")
        q=self.rho*np.eye(self.p)
        for e,b in enumerate(self.edge_ops):
            q+=b*float(w[e,0,0])@b.T
        return core.sym(q)

    def evaluate(self,w:Array)->PosteriorEvaluation:
        w=np.asarray(w,float)
        if w.shape!=(self.e_count,1,1):
            raise ValueError("bad weight shape")
        scalars=w[:,0,0]
        if np.any(scalars<=0) or np.any(~np.isfinite(scalars)):
            raise np.linalg.LinAlgError("weights must be positive")

        edge_inv=(1.0/scalars)[:,None,None]
        edge_logdet=np.log(scalars)

        q=self.assemble_q(w)
        chol=np.linalg.cholesky(q)
        logdet_q=float(2*np.log(np.diag(chol)).sum())
        tmp=np.linalg.solve(chol,self.bcat)
        z=np.linalg.solve(chol.T,tmp)

        trace_sq=float(np.sum(self.s*q))
        log_like=0.5*self.n*(logdet_q-trace_sq)

        score=np.empty_like(w)
        grad=np.empty_like(w)
        log_prior=0.0
        prior_logdet_coeff=0.5*(self.nu-self.d-1.0)

        for e,b in enumerate(self.edge_ops):
            ce=float(b.T@z[:,e:e+1])
            score_like=0.5*self.n*(ce-self.bt_s_b[e])
            score_prior=prior_logdet_coeff/scalars[e]-0.5*float(self.psi_inv[0,0])
            score[e,0,0]=score_like+score_prior
            grad[e,0,0]=-score[e,0,0]-self.volume_c/scalars[e]
            log_prior+=prior_logdet_coeff*edge_logdet[e]-0.5*float(self.psi_inv[0,0])*scalars[e]

        log_target=float(log_like+log_prior)
        phi=float(-log_target-self.volume_c*np.sum(edge_logdet))
        return PosteriorEvaluation(
            log_target_lebesgue=log_target,
            phi_intrinsic=phi,
            score_lebesgue=score,
            grad_phi=grad,
            q_matrix=q,
            logdet_q=logdet_q,
        )

    def log_target_lebesgue(self,w:Array)->float:
        return self.evaluate(w).log_target_lebesgue

    def phi_and_grad(self,w:Array):
        ev=self.evaluate(w)
        return ev.phi_intrinsic,ev.grad_phi


def scalar_airm(a:float,b:float)->float:
    if a<=0 or b<=0: raise ValueError("positive scalars required")
    return float(abs(np.log(b/a)))


def signed_log_ratio(a:float,b:float)->float:
    """Signed ER- -> ER+ deformation eta=log(b/a)."""
    if a<=0 or b<=0: raise ValueError("positive scalars required")
    return float(np.log(b/a))


def gradient_audit(
    posterior:ScalarMappedPosterior,
    w:Array,
    seed:int=123,
    eps:float=1e-6,
)->dict:
    rng=np.random.default_rng(seed)
    w=np.asarray(w,float)
    _,grad=posterior.phi_and_grad(w)
    h=rng.normal(size=w.shape)
    h*=0.05
    plus=w+eps*h
    minus=w-eps*h
    if np.min(plus)<=0 or np.min(minus)<=0:
        raise RuntimeError("audit perturbation left positive cone")
    fp=posterior.phi_and_grad(plus)[0]
    fm=posterior.phi_and_grad(minus)[0]
    numeric=float((fp-fm)/(2*eps))
    analytic=float(np.sum(grad*h))
    rel=abs(numeric-analytic)/max(1.0,abs(numeric),abs(analytic))
    return {
        "numeric_directional_derivative":numeric,
        "analytic_directional_derivative":analytic,
        "relative_error":rel,
    }
