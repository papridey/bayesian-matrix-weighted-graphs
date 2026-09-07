"""
Experiment E: leakage-free TCGA patient-level structural incompatibility
using the NEW r=1 pair-specific mapped-edge construction from Experiment C.

Per outer fold:
  ER+ reference train -> training-only normalization -> training-only pairwise
  CCA maps -> ER+ scalar mapped-edge posterior -> Qbar_A -> training-only robust
  score scaling -> clean ER+ split-conformal calibration -> held-out ER+/ER-
  scoring.

ER- is never used for normalization, map fitting, posterior fitting, score
scaling, or conformal calibration.  The frozen patient score is

    S_QA(z) = z^T Qbar_A z.

For r=1 the affine-invariant metric on positive weights becomes Euclidean in
log w, so the sampler below is an exact MH-corrected scalar-AIRM MALA in
log-weight coordinates.

Place this file at:
    experiments/tcga/run_experiment_E_scalar_outer_crossfit.py

Run from the repository root:
    python3 -u experiments/tcga/run_experiment_E_scalar_outer_crossfit.py --profile smoke
    python3 -u experiments/tcga/run_experiment_E_scalar_outer_crossfit.py --profile pilot
    caffeinate -i python3 -u experiments/tcga/run_experiment_E_scalar_outer_crossfit.py --profile paper

This V2 also saves the retained posterior weight draws, the fold split indices,
and the scalar edge lift vectors needed by Experiment E-P.  The default output
directory therefore uses the suffix "_pp_ready" so an older completed E run is
never silently resumed without the required posterior-draw artifacts.
"""
from __future__ import annotations

import argparse, hashlib, json, math, shutil, ssl, sys, time, urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

Array = np.ndarray
Edge = Tuple[int, int]
BUILD = "E_SCALAR_MAPPED_OUTER_CROSSFIT_V2_PP_READY_20260903"
ER_FIELD = "ER_Status_nature2012"
CLIN_URL = "https://tcga.xenahubs.net/download/TCGA.BRCA.sampleMap/BRCA_clinicalMatrix.gz"
ALPHA_GRID = (0.025, 0.05, 0.075, 0.10, 0.15, 0.20)


def find_repo_root(start: Path) -> Path:
    for p in (start.resolve(), *start.resolve().parents):
        if (p / "src" / "gene_module_conemala_core.py").exists():
            return p
    raise FileNotFoundError("repository root not found")

try:
    START = Path(__file__).resolve().parent
except NameError:
    START = Path.cwd()
REPO_ROOT = find_repo_root(START)
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import gene_module_conemala_core as core
import tcga_brca_data as data
import scalar_edge_maps as sem
import scaffold_orbits as scaff


def sym(a: Array) -> Array:
    a = np.asarray(a, float)
    return 0.5 * (a + a.T)


def json_safe(x):
    if isinstance(x, dict): return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [json_safe(v) for v in x]
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return json_safe(x.item())
    if isinstance(x, Path): return str(x)
    if x is pd.NA: return None
    if isinstance(x, float) and not math.isfinite(x): return None
    return x


def write_json(path: Path, obj: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(dict(obj)), f, indent=2, sort_keys=True)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse_grid(text: str) -> Tuple[float, ...]:
    v = tuple(float(x.strip()) for x in text.split(",") if x.strip())
    if not v or any(not 0 < x < 1 for x in v):
        raise argparse.ArgumentTypeError("alpha grid values must lie in (0,1)")
    return v


def module_name(i: int) -> str:
    names = ["Immune", "Metabolic", "Structural/EMT", "Signalling", "Epigenetic"]
    return names[int(i)]


def edge_name(e: Edge) -> str:
    return f"{module_name(e[0])}--{module_name(e[1])}"


# -----------------------------------------------------------------------------
# Clinical ER labels
# -----------------------------------------------------------------------------
def ensure_clinical_file(path: Optional[str], verify_ssl: bool) -> Path:
    if path:
        p = Path(path).expanduser().resolve()
        if not p.exists(): raise FileNotFoundError(p)
        return p
    cache = REPO_ROOT / "data" / "cache"
    candidates = [
        cache / "BRCA_clinicalMatrix.gz",
        cache / "TCGA_BRCA_clinicalMatrix.gz",
        cache / "TCGA.BRCA.BRCA_clinicalMatrix",
    ]
    for p in candidates:
        if p.exists(): return p
    p = cache / "BRCA_clinicalMatrix.gz"
    p.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {CLIN_URL} -> {p}")
    if verify_ssl:
        urllib.request.urlretrieve(CLIN_URL, p)
    else:
        ctx = ssl._create_unverified_context()
        with urllib.request.urlopen(CLIN_URL, context=ctx) as r, p.open("wb") as f:
            shutil.copyfileobj(r, f)
    return p


def read_clinical(path: Path, er_field: str) -> pd.DataFrame:
    compression = "gzip" if path.suffix == ".gz" else "infer"
    df = pd.read_csv(path, sep="\t", compression=compression, low_memory=False)
    if er_field in df.columns:
        return df
    dfi = pd.read_csv(path, sep="\t", compression=compression, index_col=0, low_memory=False)
    if er_field in dfi.index.astype(str):
        out = dfi.T.copy(); out.index.name = "sample"; return out.reset_index()
    near = [str(c) for c in df.columns if "ER" in str(c).upper() or "ESTROGEN" in str(c).upper()]
    raise KeyError(f"{er_field!r} not found; ER-like columns: {near[:30]}")


def patient_id(sample: str) -> str:
    s = str(sample).strip(); p = s.split("-")
    return "-".join(p[:3]) if len(p) >= 3 and p[0].upper() == "TCGA" else s


def parse_er(v) -> Optional[str]:
    if v is None or pd.isna(v): return None
    s = str(v).strip().lower()
    if not s or s in {"nan", "na", "n/a", "unknown", "not available", "[not available]"}: return None
    if s in {"negative", "neg", "er negative", "er-negative", "0"} or ("negative" in s and "positive" not in s):
        return "ER-negative"
    if s in {"positive", "pos", "er positive", "er-positive", "1"} or ("positive" in s and "negative" not in s):
        return "ER-positive"
    return None


def assign_er(panel, clin: pd.DataFrame, er_field: str) -> pd.DataFrame:
    preferred = ["sample", "sampleID", "sample_id", "_sample", "Sample", "patient", "patient_id"]
    idcol = next((c for c in preferred if c in clin.columns and c != er_field), None)
    if idcol is None:
        idcol = next(c for c in clin.columns if c != er_field)
    c = clin[[idcol, er_field]].copy()
    c[idcol] = c[idcol].astype(str).str.strip()
    c["patient_id"] = c[idcol].map(patient_id)
    c["er_context"] = c[er_field].map(parse_er)
    u = c[c.er_context.notna()].copy()
    sample_lookup = {str(s): str(l) for s, l in zip(u[idcol], u.er_context)}
    patient_lookup = {}
    for pid, g in u.groupby("patient_id"):
        vals = sorted(set(g.er_context.astype(str)))
        if len(vals) == 1: patient_lookup[str(pid)] = vals[0]
    rows = []
    for i, sid0 in enumerate(panel.sample_ids):
        sid = str(sid0)
        pid = str(panel.patient_ids[i]) if hasattr(panel, "patient_ids") else patient_id(sid)
        lab = sample_lookup.get(sid)
        src = "sample"
        if lab is None:
            lab = patient_lookup.get(pid); src = "patient" if lab is not None else "missing"
        rows.append(dict(cohort_index=i, sample_id=sid, patient_id=pid, er_context=lab, er_match_source=src))
    out = pd.DataFrame(rows)
    npos = int(np.sum(out.er_context == "ER-positive")); nneg = int(np.sum(out.er_context == "ER-negative"))
    nmiss = int(out.er_context.isna().sum())
    print(f"ER audit: ER+={npos}, ER-={nneg}, missing={nmiss}")
    if (npos, nneg) != (601, 179):
        raise RuntimeError(f"unexpected validated ER counts: ER+={npos}, ER-={nneg}; expected 601/179")
    return out


# -----------------------------------------------------------------------------
# Fold construction and normalization
# -----------------------------------------------------------------------------
def outer_folds(assignments: pd.DataFrame, k: int, seed: int) -> List[Dict[str, Array]]:
    er = assignments.er_context.to_numpy(object)
    pos = np.flatnonzero(er == "ER-positive"); neg = np.flatnonzero(er == "ER-negative")
    rng = np.random.default_rng(seed)
    pp = [np.sort(x.astype(int)) for x in np.array_split(rng.permutation(pos), k)]
    nn = [np.sort(x.astype(int)) for x in np.array_split(rng.permutation(neg), k)]
    return [dict(test_id=pp[i], test_ood=nn[i]) for i in range(k)]


def inner_split(remaining_pos: Array, fraction: float, seed: int) -> Tuple[Array, Array]:
    rng = np.random.default_rng(seed); perm = rng.permutation(np.asarray(remaining_pos, int))
    ncal = min(max(int(round(fraction * len(perm))), 20), len(perm) - 60)
    return np.sort(perm[ncal:]), np.sort(perm[:ncal])


def normalize_from_train(raw: Array, train: Array) -> Tuple[Array, Array, Array]:
    x = np.asarray(raw, float); idx = np.asarray(train, int)
    mu = x[idx].mean(0); sd = x[idx].std(0, ddof=1)
    if np.any(sd <= 1e-12) or np.any(~np.isfinite(sd)): raise RuntimeError("invalid training SD")
    z = (x - mu) / sd
    if np.max(np.abs(z[idx].mean(0))) > 1e-10: raise RuntimeError("training centering audit failed")
    return z, mu, sd

# -----------------------------------------------------------------------------
# Exact scalar-AIRM posterior and MALA in theta=log w
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class MCMCConfig:
    chains: int; burn: int; retained: int; thin: int; pilot: int; h0: float
    low: float; high: float; rhat_max: float; ess_min: float


def mcmc_config(profile: str) -> MCMCConfig:
    if profile == "smoke": return MCMCConfig(2, 100, 160, 1, 100, .02, .35, .90, 2.0, 5.)
    if profile == "pilot": return MCMCConfig(4, 1000, 2500, 2, 300, .02, .45, .80, 1.05, 400.)
    if profile == "paper": return MCMCConfig(4, 4000, 8000, 10, 500, .02, .45, .80, 1.05, 400.)
    raise ValueError(profile)


class ScalarPosterior:
    """Q(w)=rho I + sum_e w_e b_e b_e^T; w_e~Wishart_1(nu,psi)."""
    def __init__(self, y: Array, lifts: Sequence[Array], rho=.5, nu=3., psi=1/3):
        self.y = np.asarray(y, float); self.n, self.p = self.y.shape
        self.rho=float(rho); self.nu=float(nu); self.psi=float(psi)
        self.power=.5*(self.nu-2.0); self.scatter=sym(self.y.T@self.y)
        bs=[]
        for B in lifts:
            B=np.asarray(B,float)
            if B.shape==(self.p,1): b=B[:,0]
            elif B.shape==(self.p,): b=B
            elif B.shape==(1,self.p): b=B[0]
            else: raise ValueError(f"unexpected scalar lift shape {B.shape}")
            bs.append(b)
        self.b=np.stack(bs); self.E=len(bs)
        self.bSb=np.einsum("ep,pq,eq->e",self.b,self.scatter,self.b)

    def Q(self,w:Array)->Array:
        q=self.rho*np.eye(self.p)
        for e in range(self.E): q += float(w[e])*np.outer(self.b[e],self.b[e])
        return sym(q)

    def target_grad(self,theta:Array)->Tuple[float,Array]:
        theta=np.asarray(theta,float)
        if np.any(~np.isfinite(theta)) or theta.max()>50 or theta.min()<-50:
            return -np.inf,np.full_like(theta,np.nan)
        w=np.exp(theta); q=self.Q(w); sign,ld=np.linalg.slogdet(q)
        if sign<=0 or not np.isfinite(ld): return -np.inf,np.full_like(theta,np.nan)
        try: sol=np.linalg.solve(q,self.b.T)
        except np.linalg.LinAlgError: return -np.inf,np.full_like(theta,np.nan)
        bQb=np.sum(self.b.T*sol,axis=0)
        loglik=.5*self.n*ld-.5*np.trace(self.scatter@q)
        dlik=.5*self.n*bQb-.5*self.bSb
        logprior=np.sum(self.power*theta-.5*w/self.psi)
        dprior=self.power/w-.5/self.psi
        # +sum(theta) converts Lebesgue dw density to dtheta density.
        logp=float(loglik+logprior+theta.sum())
        grad=w*(dlik+dprior)+1.0
        if not np.isfinite(logp) or np.any(~np.isfinite(grad)):
            return -np.inf,np.full_like(theta,np.nan)
        return logp,grad


def logq(x:Array,mu:Array,h:float)->float:
    d=x.size; z=(x-mu)/h
    return float(-.5*z@z-d*math.log(h)-.5*d*math.log(2*math.pi))


def transition(post:ScalarPosterior,theta:Array,lp:float,g:Array,h:float,rng)->Tuple[Array,float,Array,bool,bool]:
    mf=theta+.5*h*h*g; prop=mf+h*rng.standard_normal(theta.size)
    lpp,gp=post.target_grad(prop)
    if not np.isfinite(lpp) or np.any(~np.isfinite(gp)): return theta,lp,g,False,True
    mr=prop+.5*h*h*gp
    la=lpp-lp+logq(theta,mr,h)-logq(prop,mf,h)
    if math.log(rng.uniform())<min(0.,la): return prop,lpp,gp,True,False
    return theta,lp,g,False,False


def pilot_accept(post:ScalarPosterior,h:float,n:int,seed:int)->Tuple[float,float]:
    rng=np.random.default_rng(seed); th=.02*rng.standard_normal(post.E); lp,g=post.target_grad(th)
    a=f=0
    for _ in range(n):
        th,lp,g,ok,bad=transition(post,th,lp,g,h,rng); a+=int(ok); f+=int(bad)
    return a/max(n,1),f/max(n,1)


def tune_h(post:ScalarPosterior,cfg:MCMCConfig,seed:int)->Tuple[float,pd.DataFrame]:
    hs=np.unique(cfg.h0*(2.0**np.arange(-5,6,dtype=float))); rows=[]; best=None
    mid=.5*(cfg.low+cfg.high)
    for k,h in enumerate(hs):
        acc,fail=pilot_accept(post,float(h),cfg.pilot,seed+k)
        score=(100+fail) if fail>.05 else (abs(acc-mid) if cfg.low<=acc<=cfg.high else 10+abs(acc-mid))
        rows.append(dict(candidate_h=float(h),pilot_acceptance=acc,pilot_failure_rate=fail))
        if best is None or score<best[0]: best=(score,float(h))
    tab=pd.DataFrame(rows); tab["selected"]=np.isclose(tab.candidate_h,best[1]); return best[1],tab


def run_chain(post:ScalarPosterior,cfg:MCMCConfig,h:float,seed:int,c:int)->Dict[str,object]:
    rng=np.random.default_rng(seed)
    th=.05*(c-.5*(cfg.chains-1))*np.ones(post.E)+.02*rng.standard_normal(post.E)
    lp,g=post.target_grad(th); ab=ap=fail=0
    for _ in range(cfg.burn):
        th,lp,g,ok,bad=transition(post,th,lp,g,h,rng); ab+=int(ok); fail+=int(bad)
    draws=np.empty((cfg.retained,post.E)); keep=0; nt=cfg.retained*cfg.thin
    for t in range(nt):
        th,lp,g,ok,bad=transition(post,th,lp,g,h,rng); ap+=int(ok); fail+=int(bad)
        if (t+1)%cfg.thin==0: draws[keep]=th; keep+=1
    return dict(theta=draws,burn_acc=ab/max(cfg.burn,1),prod_acc=ap/max(nt,1),fail=fail/max(cfg.burn+nt,1))


def split_rhat(x:Array)->Array:
    x=np.asarray(x,float); C,N,P=x.shape; h=N//2
    z=np.concatenate([x[:,:h],x[:,h:2*h]],axis=0); m,n,_=z.shape
    cm=z.mean(1); cv=z.var(1,ddof=1); W=cv.mean(0); B=n*cm.var(0,ddof=1)
    vh=(n-1)/n*W+B/n; out=np.ones(P); mask=W>0; out[mask]=np.sqrt(vh[mask]/W[mask]); return out


def acf_fft(x:Array)->Array:
    x=np.asarray(x,float); x=x-x.mean(); n=len(x); den=x@x
    if n<2 or den<=0: return np.ones(n)
    size=1<<(2*n-1).bit_length(); f=np.fft.rfft(x,n=size)
    ac=np.fft.irfft(f*np.conjugate(f),n=size)[:n]/np.arange(n,0,-1)
    return ac/ac[0]


def ess_one(ch:Array)->float:
    ch=np.asarray(ch,float); m,n=ch.shape; rho=np.mean([acf_fft(ch[j]) for j in range(m)],axis=0); tau=1.; t=1
    while t+1<n:
        pair=rho[t]+rho[t+1]
        if not np.isfinite(pair) or pair<=0: break
        tau+=2*pair; t+=2
    return float(min(m*n,m*n/max(tau,1.)))


def diagnostics(theta:Array,results:Sequence[Mapping[str,object]],edges:Sequence[Edge],cfg:MCMCConfig)->Tuple[pd.DataFrame,Dict[str,object]]:
    rh=split_rhat(theta); es=np.array([ess_one(theta[:,:,j]) for j in range(theta.shape[2])])
    tab=pd.DataFrame(dict(edge=[edge_name(e) for e in edges],split_rhat=rh,ess=es))
    s=dict(max_split_rhat=float(rh.max()),min_ess=float(es.min()),mean_burn_acceptance=float(np.mean([r['burn_acc'] for r in results])),mean_production_acceptance=float(np.mean([r['prod_acc'] for r in results])),max_numerical_failure_rate=float(np.max([r['fail'] for r in results])))
    s['passed']=bool(s['max_split_rhat']<=cfg.rhat_max and s['min_ess']>=cfg.ess_min and s['max_numerical_failure_rate']==0.)
    return tab,s

# -----------------------------------------------------------------------------
# Score, conformal p-values, metrics
# -----------------------------------------------------------------------------
def qscore(z:Array,q:Array)->Array:
    return np.einsum("ni,ij,nj->n",np.asarray(z,float),q,np.asarray(z,float))


def robust_fit(s:Array)->Tuple[float,float]:
    s=np.asarray(s,float); c=float(np.median(s)); mad=float(np.median(np.abs(s-c))); scale=1.4826*mad
    if not np.isfinite(scale) or scale<=1e-12: scale=float(np.std(s,ddof=1))
    if not np.isfinite(scale) or scale<=1e-12: scale=1.
    return c,scale


def conformal_p(cal:Array,qry:Array)->Array:
    cal=np.asarray(cal,float); qry=np.asarray(qry,float)
    return (1.+np.sum(cal[:,None]>=qry[None,:],axis=0))/(len(cal)+1.)


def auc(y:Array,s:Array)->float:
    y=np.asarray(y,int); s=np.asarray(s,float); p=s[y==1]; n=s[y==0]; d=p[:,None]-n[None,:]
    return float(np.mean(d>0)+.5*np.mean(d==0))


def ap(y:Array,s:Array)->float:
    y=np.asarray(y,int); s=np.asarray(s,float); npos=int(np.sum(y==1)); order=np.argsort(-s,kind="mergesort"); ys=y[order]
    tp=np.cumsum(ys==1); fp=np.cumsum(ys==0); prec=tp/np.maximum(tp+fp,1)
    return float(np.sum(prec[ys==1])/npos)


def classify(y:Array,p:Array,alpha:float)->Dict[str,object]:
    y=np.asarray(y,int); pred=(np.asarray(p,float)<=alpha).astype(int)
    tp=int(np.sum((pred==1)&(y==1))); fp=int(np.sum((pred==1)&(y==0))); fn=int(np.sum((pred==0)&(y==1))); tn=int(np.sum((pred==0)&(y==0)))
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,tpr=tp/(tp+fn),fpr=fp/(fp+tn),precision=tp/(tp+fp) if tp+fp else float('nan'),specificity=tn/(tn+fp))


def wilson(k:int,n:int,z=1.959963984540054)->Tuple[float,float]:
    ph=k/n; z2=z*z; den=1+z2/n; center=(ph+z2/(2*n))/den; half=z*math.sqrt(ph*(1-ph)/n+z2/(4*n*n))/den
    return max(0.,center-half),min(1.,center+half)


def bootstrap_ci(y:Array,s:Array,B:int,seed:int)->Dict[str,float]:
    y=np.asarray(y,int); s=np.asarray(s,float); i0=np.flatnonzero(y==0); i1=np.flatnonzero(y==1); rng=np.random.default_rng(seed)
    aa=np.empty(B); pp=np.empty(B)
    for b in range(B):
        idx=np.r_[rng.choice(i0,len(i0),replace=True),rng.choice(i1,len(i1),replace=True)]
        aa[b]=auc(y[idx],s[idx]); pp[b]=ap(y[idx],s[idx])
    return dict(auc_lo=float(np.quantile(aa,.025)),auc_hi=float(np.quantile(aa,.975)),ap_lo=float(np.quantile(pp,.025)),ap_hi=float(np.quantile(pp,.975)))


def run_fold(fidx:int,spec:Mapping[str,Array],all_pos:Array,panel,assign:pd.DataFrame,edges:Sequence[Edge],args,out:Path)->Tuple[pd.DataFrame,Dict[str,object]]:
    fno=fidx+1; fd=out/f"fold_{fno:02d}"; fd.mkdir(parents=True,exist_ok=True)
    pred_path=fd/"fold_test_predictions.csv"; sum_path=fd/"fold_summary.json"
    if pred_path.exists() and sum_path.exists() and not args.force:
        with sum_path.open() as f: sm=json.load(f)
        if sm.get('build')!=BUILD: raise RuntimeError(f"fold {fno} belongs to another build; use --force")
        print(f"[resume] fold {fno}"); return pd.read_csv(pred_path),sm

    tid=np.asarray(spec['test_id'],int); tood=np.asarray(spec['test_ood'],int)
    remaining=np.setdiff1d(all_pos,tid); train,cal=inner_split(remaining,args.calibration_fraction,args.seed+10000+fidx)
    sets={'train':train,'cal':cal,'test_id':tid,'test_ood':tood}
    names=list(sets)
    for i,a in enumerate(names):
        for b in names[i+1:]:
            if np.intersect1d(sets[a],sets[b]).size: raise RuntimeError(f"fold {fno} leakage {a}/{b}")

    print("\n"+"="*72); print(f"OUTER FOLD {fno}/{args.n_folds}: train ER+={len(train)}, cal ER+={len(cal)}, test ER+={len(tid)}, test ER-={len(tood)}")

    # Save the exact fold roles so downstream posterior-predictive scoring can
    # reuse the identical leakage-free split without reconstructing it.
    np.savez_compressed(
        fd/'fold_indices.npz',
        reference_train_idx=np.asarray(train,dtype=np.int64),
        calibration_idx=np.asarray(cal,dtype=np.int64),
        test_id_idx=np.asarray(tid,dtype=np.int64),
        test_ood_idx=np.asarray(tood,dtype=np.int64),
    )

    z,mu,sd=normalize_from_train(panel.raw_expression,train)
    pd.DataFrame({'gene':core.GENES,'reference_train_mean':mu,'reference_train_sd':sd}).to_csv(fd/'training_only_normalization.csv',index=False)

    # Critical no-leakage change relative to descriptive Experiment C:
    # maps are fit only on ER+ reference-training expression in this fold.
    maps=sem.fit_all_maps(z[train],edges,ridge=args.cca_ridge)
    sem.save_maps(fd/'scalar_edge_maps.npz',maps); audit=sem.audit_table(maps)
    audit.to_csv(fd/'scalar_edge_map_audit.csv',index=False); sem.loading_table(maps).to_csv(fd/'scalar_edge_map_loadings.csv',index=False)
    lifts=sem.build_edge_lifts(maps,edges,p=z.shape[1])

    # Save the lifted r_e=1 edge operators in a simple E x p representation.
    # If b_e is row e below, then b_e^T z = delta_e(z).
    b_vectors=[]
    for B in lifts:
        B=np.asarray(B,float)
        if B.shape==(z.shape[1],1):
            b=B[:,0]
        elif B.shape==(z.shape[1],):
            b=B
        elif B.shape==(1,z.shape[1]):
            b=B[0]
        else:
            raise ValueError(f"unexpected scalar lift shape {B.shape}")
        b_vectors.append(np.asarray(b,float))
    b_vectors=np.stack(b_vectors,axis=0)
    np.savez_compressed(
        fd/'scalar_edge_lifts.npz',
        b_vectors=b_vectors,
        edge_names=np.asarray([edge_name(e) for e in edges],dtype='U64'),
    )

    post=ScalarPosterior(z[train],lifts,rho=args.rho,nu=args.nu,psi=args.psi); cfg=mcmc_config(args.profile)
    h,tune=tune_h(post,cfg,args.seed+100000+1000*fidx); tune.to_csv(fd/'sampler_tuning.csv',index=False)
    print(f"selected h={h:.6g}, pilot acc={float(tune.loc[tune.selected,'pilot_acceptance'].iloc[0]):.3f}")
    res=[]; t0=time.perf_counter()
    for c in range(cfg.chains):
        r=run_chain(post,cfg,h,args.seed+200000+10000*fidx+c,c); res.append(r)
        print(f" chain {c+1}: burn={r['burn_acc']:.3f}, prod={r['prod_acc']:.3f}, fail={r['fail']:.4f}")
    runtime=time.perf_counter()-t0; theta=np.stack([r['theta'] for r in res])
    dtab,dsm=diagnostics(theta,res,edges,cfg); dtab.to_csv(fd/'sampler_diagnostics.csv',index=False)
    if args.profile!='smoke' and not dsm['passed']: raise RuntimeError(f"fold {fno} diagnostic gate failed: {dsm}")

    # Retain the actual posterior draws for Experiment E-P.  These draws are
    # saved only after the diagnostic gate has passed (except in smoke mode).
    weights=np.exp(theta)
    np.savez_compressed(
        fd/'posterior_weight_draws.npz',
        weights_by_chain=weights,
        theta_by_chain=theta,
    )

    meanw=weights.mean(axis=(0,1)); qbar=post.Q(meanw); mineig=float(np.linalg.eigvalsh(qbar).min())
    pd.DataFrame({'edge':[edge_name(e) for e in edges],'posterior_mean_weight':meanw,'posterior_mean_log_weight':theta.mean(axis=(0,1))}).to_csv(fd/'posterior_mean_weights.csv',index=False)
    np.savez_compressed(fd/'reference_geometry.npz',posterior_mean_weights=meanw,posterior_mean_precision=qbar)

    raw=qscore(z,qbar); center,scale=robust_fit(raw[train]); scaled=(raw-center)/scale
    write_json(fd/'score_scaling.json',{'fit_on':'ER-positive reference-training only','score':'z^T Qbar_A z','center':center,'scale':scale})
    cals=scaled[cal]
    pd.DataFrame({'cohort_index':cal,'sample_id':[str(panel.sample_ids[i]) for i in cal],'raw_score':raw[cal],'scaled_score':cals}).to_csv(fd/'calibration_scores.csv',index=False)

    idx=np.r_[tid,tood]; y=np.r_[np.zeros(len(tid),int),np.ones(len(tood),int)]; ss=scaled[idx]; pv=conformal_p(cals,ss); cl=classify(y,pv,args.alpha)
    pred=pd.DataFrame({'fold':fno,'cohort_index':idx,'sample_id':[str(panel.sample_ids[i]) for i in idx],'patient_id':[str(panel.patient_ids[i]) if hasattr(panel,'patient_ids') else patient_id(panel.sample_ids[i]) for i in idx],'er_context':[assign.loc[i,'er_context'] for i in idx],'ood_label':y,'raw_mapped_precision_energy':raw[idx],'scaled_mapped_precision_energy':ss,'conformal_pvalue':pv,'primary_alpha':args.alpha,'primary_alarm':(pv<=args.alpha).astype(int)}).sort_values('cohort_index')
    pred.to_csv(pred_path,index=False)

    sm={'build':BUILD,'fold':fno,'profile':args.profile,'n_reference_train_er_positive':len(train),'n_calibration_er_positive':len(cal),'n_outer_test_er_positive':len(tid),'n_outer_test_er_negative':len(tood),'normalization_fit_on_reference_train_only':True,'edge_maps_fit_on_reference_train_only':True,'posterior_draws_saved':True,'posterior_draw_file':'posterior_weight_draws.npz','fold_indices_saved':True,'scalar_edge_lifts_saved':True,'er_negative_used_for_fit_or_calibration':False,'cca_ridge':args.cca_ridge,'rho':args.rho,'nu':args.nu,'psi':args.psi,'prior_mean_weight':args.nu*args.psi,'selected_step_size':h,'sampler_runtime_sec':runtime,'sampler':dsm,'qbar_min_eigenvalue':mineig,'map_projected_corr_min':float(audit.empirical_projected_corr.min()),'map_projected_corr_mean':float(audit.empirical_projected_corr.mean()),'score_center':center,'score_scale':scale,'primary_alpha':args.alpha,'auroc':auc(y,ss),'auprc':ap(y,ss),**cl}
    write_json(sum_path,sm); return pred,sm

# -----------------------------------------------------------------------------
# End-to-end aggregation
# -----------------------------------------------------------------------------
def run(args) -> None:
    out=(REPO_ROOT/(args.output_dir or f"results/experiment_E/scalar_outer_crossfit_{args.profile}_pp_ready")).resolve(); out.mkdir(parents=True,exist_ok=True)
    print("EXPERIMENT E -- SCALAR MAPPED-EDGE OUTER CROSSFIT (PP-READY V2)")
    print("repo:",REPO_ROOT); print("output:",out); print("build:",BUILD)

    expr=data.ensure_expression_file(REPO_ROOT,args.expression_path,not args.no_ssl_verify); panel=data.load_primary_panel(expr)
    if not hasattr(panel,'raw_expression'): raise AttributeError("panel.raw_expression is required for training-only fold normalization")
    clin_path=ensure_clinical_file(args.clinical_path,not args.no_ssl_verify); clin=read_clinical(clin_path,args.er_field)
    assign=assign_er(panel,clin,args.er_field); assign.to_csv(out/'er_assignments.csv',index=False)

    edges=list(scaff.complete_graph_edges(core.M))
    if len(edges)!=10: raise RuntimeError(f"expected K5=10 edges, got {len(edges)}")
    folds=outer_folds(assign,args.n_folds,args.outer_seed); er=assign.er_context.to_numpy(object); all_pos=np.flatnonzero(er=='ER-positive')

    manifest=[]
    for f,s in enumerate(folds,1):
        manifest += [dict(fold=f,cohort_index=int(i),er_context='ER-positive',outer_role='test_id') for i in s['test_id']]
        manifest += [dict(fold=f,cohort_index=int(i),er_context='ER-negative',outer_role='test_ood') for i in s['test_ood']]
    pd.DataFrame(manifest).to_csv(out/'outer_fold_manifest.csv',index=False)

    preds=[]; sums=[]
    for f,s in enumerate(folds):
        p,sm=run_fold(f,s,all_pos,panel,assign,edges,args,out); preds.append(p); sums.append(sm)
    oof=pd.concat(preds,ignore_index=True).sort_values('cohort_index').reset_index(drop=True)
    if oof.cohort_index.duplicated().any(): raise RuntimeError("duplicate OOF patient")
    expected=np.sort(assign.loc[assign.er_context.notna(),'cohort_index'].to_numpy(int)); got=np.sort(oof.cohort_index.to_numpy(int))
    if not np.array_equal(expected,got): raise RuntimeError("OOF patients do not exactly cover all ER-labeled patients")
    if len(oof)!=780: raise RuntimeError(f"expected 780 OOF patients, got {len(oof)}")
    oof.to_csv(out/'outer_oof_predictions.csv',index=False)

    foldtab=pd.DataFrame([{'fold':s['fold'],'n_reference_train_er_positive':s['n_reference_train_er_positive'],'n_calibration_er_positive':s['n_calibration_er_positive'],'n_test_er_positive':s['n_outer_test_er_positive'],'n_test_er_negative':s['n_outer_test_er_negative'],'selected_step_size':s['selected_step_size'],'max_split_rhat':s['sampler']['max_split_rhat'],'min_ess':s['sampler']['min_ess'],'production_acceptance':s['sampler']['mean_production_acceptance'],'numerical_failure_rate':s['sampler']['max_numerical_failure_rate'],'auroc':s['auroc'],'auprc':s['auprc'],'tpr':s['tpr'],'fpr':s['fpr'],'precision':s['precision']} for s in sums])
    foldtab.to_csv(out/'outer_fold_metrics.csv',index=False)

    y=oof.ood_label.to_numpy(int); score=oof.scaled_mapped_precision_energy.to_numpy(float); pv=oof.conformal_pvalue.to_numpy(float)
    rank_auc=auc(y,score); rank_ap=ap(y,score); cl=classify(y,pv,args.alpha); ci=bootstrap_ci(y,score,args.bootstrap_reps,args.bootstrap_seed)
    npos=int(np.sum(y==1)); nid=int(np.sum(y==0)); tci=wilson(cl['tp'],npos); fci=wilson(cl['fp'],nid)

    main={'build':BUILD,'evaluation':f'{args.n_folds}-fold outer cross-fitted internal evaluation','representation':'fold-specific r=1 pair-specific CCA mapped-edge K5','score':'z^T Qbar_A z, robustly scaled within fold using ER+ reference train','primary_alpha':args.alpha,'n_outer_folds':args.n_folds,'n_oof_total':len(oof),'n_oof_id_er_positive':nid,'n_oof_ood_er_negative':npos,'pooled_auroc':rank_auc,'pooled_auroc_ci95_low':ci['auc_lo'],'pooled_auroc_ci95_high':ci['auc_hi'],'pooled_auprc':rank_ap,'pooled_auprc_ci95_low':ci['ap_lo'],'pooled_auprc_ci95_high':ci['ap_hi'],'pooled_tpr':cl['tpr'],'pooled_tpr_wilson95_low':tci[0],'pooled_tpr_wilson95_high':tci[1],'pooled_fpr':cl['fpr'],'pooled_fpr_wilson95_low':fci[0],'pooled_fpr_wilson95_high':fci[1],'pooled_precision':cl['precision'],'pooled_specificity':cl['specificity'],'pooled_tp':cl['tp'],'pooled_fp':cl['fp'],'pooled_fn':cl['fn'],'pooled_tn':cl['tn'],'fold_mean_auroc':float(foldtab.auroc.mean()),'fold_sd_auroc':float(foldtab.auroc.std(ddof=1)),'fold_mean_auprc':float(foldtab.auprc.mean()),'fold_sd_auprc':float(foldtab.auprc.std(ddof=1))}
    pd.DataFrame([main]).to_csv(out/'outer_main_paper_metrics.csv',index=False)

    alpha_rows=[]
    for a in sorted(set(tuple(args.alpha_grid)+(args.alpha,))): alpha_rows.append({'alpha':a,**classify(y,pv,a)})
    pd.DataFrame(alpha_rows).to_csv(out/'outer_conformal_alpha_sensitivity.csv',index=False)

    summary={'build':BUILD,'evaluation_design':{'type':'outer cross-fitted internal evaluation','reference_population':'ER-positive','contrast_population':'ER-negative','n_outer_folds':args.n_folds,'graph':'K5 over five prespecified modules','mapped_edge_dimension':1,'normalization_fit_inside_each_fold':True,'CCA_maps_fit_inside_each_fold':True,'CCA_map_population':'ER-positive reference-training only','posterior_fit_population':'ER-positive reference-training only','score_scaling_population':'ER-positive reference-training only','conformal_calibration_population':'clean ER-positive only','ER_negative_used_for_training_or_calibration':False,'score':'z^T Qbar_A z','primary_alpha':args.alpha},'pooled_metrics':main,'data_provenance':{'expression_path':str(Path(expr).resolve()),'expression_sha256':file_sha256(Path(expr)),'clinical_path':str(clin_path.resolve()),'clinical_sha256':file_sha256(clin_path),'clinical_er_field':args.er_field,'n_primary_tumors':int(panel.selected_n),'n_er_positive':601,'n_er_negative':179,'n_er_missing':317},'hyperparameters':{'cca_ridge':args.cca_ridge,'rho':args.rho,'nu':args.nu,'psi':args.psi,'prior_mean_weight':args.nu*args.psi,'outer_seed':args.outer_seed,'inner_seed_base':args.seed,'calibration_fraction':args.calibration_fraction,'bootstrap_reps':args.bootstrap_reps,'bootstrap_seed':args.bootstrap_seed},'folds':sums,'interpretation':'Leakage-controlled internal cross-fitted evaluation after freezing the mapped-edge method; not an independent external-cohort replication.'}
    write_json(out/'outer_summary.json',summary)

    print("\nFINAL OOF RESULTS")
    print("-----------------")
    print(f"AUROC={rank_auc:.3f} [{ci['auc_lo']:.3f},{ci['auc_hi']:.3f}]")
    print(f"AUPRC={rank_ap:.3f} [{ci['ap_lo']:.3f},{ci['ap_hi']:.3f}]")
    print(f"alpha={args.alpha:g}: TP={cl['tp']}, FP={cl['fp']}, FN={cl['fn']}, TN={cl['tn']}")
    print(f"TPR={cl['tpr']:.3f} [{tci[0]:.3f},{tci[1]:.3f}]")
    print(f"FPR={cl['fpr']:.3f} [{fci[0]:.3f},{fci[1]:.3f}]")
    print(f"Precision={cl['precision']:.3f}")
    print("outputs:",out)


def parser():
    p=argparse.ArgumentParser(description='Experiment E with fold-specific scalar mapped-edge TCGA geometry')
    p.add_argument('--profile',choices=('smoke','pilot','paper'),default='smoke'); p.add_argument('--output-dir',default=None)
    p.add_argument('--expression-path',default=None); p.add_argument('--clinical-path',default=None); p.add_argument('--er-field',default=ER_FIELD); p.add_argument('--no-ssl-verify',action='store_true')
    p.add_argument('--n-folds',type=int,default=5); p.add_argument('--outer-seed',type=int,default=20260828); p.add_argument('--seed',type=int,default=20260902); p.add_argument('--calibration-fraction',type=float,default=.20)
    p.add_argument('--cca-ridge',type=float,default=.05); p.add_argument('--rho',type=float,default=.5); p.add_argument('--nu',type=float,default=3.0); p.add_argument('--psi',type=float,default=1/3)
    p.add_argument('--alpha',type=float,default=.05); p.add_argument('--alpha-grid',type=parse_grid,default=ALPHA_GRID); p.add_argument('--bootstrap-reps',type=int,default=2000); p.add_argument('--bootstrap-seed',type=int,default=20260903); p.add_argument('--force',action='store_true')
    return p


def validate(args):
    if args.n_folds<2: raise ValueError('n-folds must be >=2')
    if not .05<=args.calibration_fraction<=.50: raise ValueError('calibration-fraction must lie in [.05,.50]')
    if not 0<args.alpha<1: raise ValueError('alpha must lie in (0,1)')
    if args.cca_ridge<0 or args.rho<=0 or args.nu<=0 or args.psi<=0: raise ValueError('invalid positive hyperparameter')
    if args.bootstrap_reps<100: raise ValueError('bootstrap-reps must be >=100')


if __name__=='__main__':
    A=parser().parse_args(); validate(A); run(A)
