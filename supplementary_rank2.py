"""Additional rank-two cases with proportional dimensions and altered signal geometry."""
import argparse
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix
from threadpoolctl import threadpool_limits
from tqdm import tqdm
from cca_real.cca import WeightedMoments, gram_moments, solve
from cca_real.metrics import Reference, reference, recovery
from cca_real.sampling import PILOT_RULE, fit_poisson_rows, calibrate, scores
from grid_core import SimulatedTraining, population_view, bounded, check_checkpoints
POPULATIONS = {
    "Gaussian": (.80,.65,.25), "t5": (.80,.65,.25),
    "One-sided scale": (.80,.65,.25), "Retained tie": (.65,.65,.25),
    "Narrow gap": (.80,.65,.60),
}

SEED = 20261123
K = 2
M_GRID = tuple(range(1200, 3001, 200))
PILOT_GRID = (100, 300, 500, 700, 900)
DIM_GRID = (10, 30, 50, 70, 90)
MODELS = tuple(POPULATIONS)

def draw(n, p, model, rng, q=None):
    q = 3*p//5 if q is None else q
    xr, xb, xm = population_view(p, .6, 0)
    yr, yb, ym = population_view(q, .3, p)
    xt, yt = xb.T @ xr, yb.T @ yr
    rho = np.zeros(q)
    rho[:3] = POPULATIONS[model]
    x, y = np.empty((n,p)), np.empty((n,q))
    for lo in range(0, n, 8192):
        sl = slice(lo, min(n, lo+8192))
        z = rng.standard_normal((sl.stop-lo,p))
        v = rng.standard_normal((len(z),q))*np.sqrt(1-rho*rho)
        paired = min(p,q)
        v[:,:paired] += z[:,:paired]*rho[:paired]
        if model == "t5":
            radial = np.sqrt(3/rng.chisquare(5, (len(z),1)))
            z *= radial
            v *= radial
        if model == "One-sided scale":
            z[:,q:] *= np.where(rng.random((len(z),1)) < .05, 4., 1.)/np.sqrt(1.75)
        x[sl], y[sl] = z@xt + xm, v@yt + ym
    return SimulatedTraining(x,y), Reference(xr,yr,xb[:,:K],yb[:,:K])

def subfit(data, ids, w=None, full=False):
    acc = WeightedMoments(data.p, data.q)
    acc.add(data.x[ids], data.y[ids], w)
    return solve(acc.finish(), K, full=full, empty=not len(ids))

def sketch(data, B, u, sign):
    bucket = (B*u).astype(np.int32)
    S = csc_matrix((sign,bucket,np.arange(data.n+1,dtype=np.int32)), shape=(B,data.n))
    count = np.bincount(bucket, weights=sign, minlength=B)
    x = S@data.x - count[:,None]*data.x.mean(axis=0)
    y = S@data.y - count[:,None]*data.y.mean(axis=0)
    return solve(gram_moments(x,y,data.n),K)

def simulate(n,p,model,rep,q_override=None):
    key = [SEED,n,p,MODELS.index(model),rep]
    if q_override is not None:
        key.extend([314,q_override])
    seeds = np.random.SeedSequence(key).spawn(4)
    data_rng, pilot_rng, final_rng, sketch_rng = map(np.random.default_rng,seeds)
    data, truth = draw(n,p,model,data_rng,q_override)
    u0, u = pilot_rng.random(n), final_rng.random(n)
    h, sign = sketch_rng.random(n), 2.*sketch_rng.integers(0,2,n,dtype=np.int8)-1.
    full = data.fit(K,full=True)
    empirical = reference(full,K)
    if empirical is None:
        raise RuntimeError(f"Full fit failed at {(n,p,model,rep)}")
    oracle,reason = scores(data,full,K,"OF")
    if oracle is None and reason != "zero_scores":
        raise RuntimeError(f"Oracle failed at {(n,p,model,rep)}")
    rows = []
    def measures(fit):
        lx,ly,_ = recovery(empirical,fit,K)
        px,py,_ = recovery(truth,fit,K)
        rhoerr = np.sum((fit.rho[:K]-POPULATIONS[model][:K])**2) if fit.regular else np.nan
        return (lx+ly,px+py,rhoerr,fit.status)
    configs = [(500,2000)]
    max_size = max(a+b for a,b in configs)
    short = np.argpartition(u,max_size)[:max_size]
    order = short[np.argsort(u[short])]
    base = {}
    for size in {v for a,b in configs for v in (b,a+b)}:
        idx = np.flatnonzero(u<size/n)
        base["U",size] = (*measures(subfit(data,idx)),len(idx))
        base["SRS",size] = (*measures(subfit(data,order[:size])),size)
    sk = {B:measures(sketch(data,B,h,sign)) for B in {a+b for a,b in configs}}
    full_metrics = (0.,*measures(full)[1:])
    for m0 in sorted({a for a,b in configs}):
        idx0 = np.flatnonzero(u0<m0/n)
        pf = subfit(data,idx0,full=True)
        allocations = {key:scores(data,pf,K,key) for key in ("PF","PL")}
        for a,m in configs:
            if a!=m0:
                continue
            def record(key,result,final,pilot=0,pilot_status="",fallback="",sketch_rows=0):
                rows.append((n,p,data.q,model,rep,m0,m,key,*result,final,pilot,pilot_status,fallback,sketch_rows))
            record("F",full_metrics,n)
            for suffix,size in (("m",m),("B",m+m0)):
                for label in ("U","SRS"):
                    *r,final=base[label,size]
                    record(label+"_"+suffix,r,final)
            record("CS_B",sk[m0+m],0,sketch_rows=m0+m)
            for key,(score,why) in {**allocations,"OF":(oracle,reason)}.items():
                prob = bounded(score,n,m)
                idx = np.flatnonzero(u<prob)
                fit = fit_poisson_rows(data, K, idx, prob)
                record(key,measures(fit),len(idx),len(idx0) if key!="OF" else 0,
                       pf.status if key!="OF" else "",why)
    return rows

COLUMNS = "N p q model rep m0 m method L_full L_pop root_se status final_count pilot_count pilot_status fallback sketch_rows".split()

def tasks(mode,reps,start):
    for rep in range(start,start+reps):
        if mode=="proportional":
            for p in DIM_GRID:
                for model in MODELS[:2]:
                    yield (100000,p,model,rep)
        else:
            for model in MODELS[2:]:
                yield (100000,50,model,rep)

def shard(job):
    name,batch,out=job
    dest=out/(name+".csv")
    if dest.exists():
        return
    rows = [row for args in batch for row in simulate(*args)]
    tmp=dest.with_suffix(".tmp")
    pd.DataFrame(rows,columns=COLUMNS).assign(pilot_rule=PILOT_RULE).to_csv(tmp,index=False)
    tmp.replace(dest)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--mode",choices=["proportional","stress"],default="stress")
    cli.add_argument("--reps",type=int,default=200)
    cli.add_argument("--start",type=int,default=1)
    cli.add_argument("--jobs",type=int,default=6)
    args=cli.parse_args()
    if min(args.reps,args.start,args.jobs)<1:
        cli.error("reps, start and jobs must be positive")
    args.out.mkdir(parents=True,exist_ok=True)
    check_checkpoints(args.out)
    work = []
    for cfg in tasks(args.mode,args.reps,args.start):
        n,p,model,rep = cfg[:4]
        work.append((f"{args.mode}-{n}-{p}-{MODELS.index(model)}-{rep:03d}",[cfg],args.out))
    work = [job for job in work if not (args.out/(job[0]+".csv")).exists()]
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=threadpool_limits,initargs=(1,)) as executor:
        futures=[executor.submit(shard,j) for j in work]
        for f in tqdm(as_completed(futures),total=len(futures),desc=args.mode,unit="dataset",mininterval=15):
            f.result()

if __name__=="__main__":
    main()
