"""Canonical-direction and subspace recovery for 100,000 iid pairs."""
import os
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix
from threadpoolctl import threadpool_limits
from tqdm import tqdm
from cca_real.cca import WeightedMoments, gram_moments, solve
from cca_real.metrics import Reference, reference, recovery
from cca_real.sampling import PILOT_RULE, fit_poisson_rows, scores
from grid_core import bounded, check_checkpoints, SimulatedTraining, population_view

N=100000
SEED=20261123
P=(10,30,50,70,90)
M=tuple(range(1200,3001,200))
M0=(100,300,500,700,900)
SPECTRA={"rank1":(.80,.25),"rank2":(.80,.65,.25),"rank5":(.90,.82,.74,.66,.58,.25),"tie5":(.70,.70,.70,.70,.70,.25)}
METHODS=("PF","PL","U_m","SRS_m","U_B","SRS_B","CS_B","OF","F")
K={name:len(spec)-1 for name,spec in SPECTRA.items()}
def designs():
    for law in ("Gaussian","t5"):
        for p in P:
            for e in ("rank1","rank2"):
                yield e,law,p
        yield "rank5",law,50
    yield "tie5","t5",50

def budgets(e,p):
    cells={(500,2000)}
    if p==50:
        cells.update((500,m) for m in M)
        if e in ("rank1","rank2"):
            cells.update((m0,2000) for m0 in M0)
    return sorted(cells)

def rngs(e,law,p,r,timing=False):
    law_id=int(law=="t5")
    if timing: key=[SEED,913,N,K[e],p,30,r]
    elif e=="rank2":
        key=[SEED,N,p,law_id,r]
        if p!=50:key.extend([314,30])
    else:key=[SEED,829,N,list(SPECTRA).index(e),law_id,p,30,r]
    return [np.random.default_rng(s) for s in np.random.SeedSequence(key).spawn(15)]

def blocks(size):
    targets=np.zeros((size,5));other=[]
    for j,ids in enumerate(np.array_split(np.arange(size),5)):
        width=len(ids)
        targets[ids,j]=1/np.sqrt(width)
        for freq in range(1,width):
            v=np.zeros(size)
            v[ids]=np.sqrt(2/width)*np.cos(np.pi*(np.arange(width)+.5)*freq/width)
            other.append(v)
    return np.column_stack([targets,*other])

def data(e,law,p,rng,q=30):
    k=K[e]
    xr,xb,xm=population_view(p,.6,0);yr,yb,ym=population_view(q,.3,p)
    if k==5:xb,yb=blocks(p),blocks(q)
    xt,yt=xb.T@xr,yb.T@yr
    rho=np.zeros(q);rho[:len(SPECTRA[e])]=SPECTRA[e]
    x,y=np.empty((N,p)),np.empty((N,q))
    for lo in range(0,N,8192):
        sl=slice(lo,min(lo+8192,N))
        z=rng.standard_normal((sl.stop-lo,p))
        v=rng.standard_normal((len(z),q))*np.sqrt(1-rho*rho)
        paired=min(p,q)
        v[:,:paired]+=z[:,:paired]*rho[:paired]
        if law=="t5":
            radial=np.sqrt(3/rng.chisquare(5,(len(z),1)))
            z*=radial;v*=radial
        x[sl]=z@xt+xm;y[sl]=v@yt+ym
    return SimulatedTraining(x,y),Reference(xr,yr,xb[:,:k],yb[:,:k])

def subfit(d,k,idx,w=None,full=False):
    acc=WeightedMoments(d.p,d.q)
    acc.add(d.x[idx],d.y[idx],w)
    return solve(acc.finish(),k,full=full,empty=not len(idx))

def sketch(d,k,B,h,sign,means):
    bucket=(B*h).astype(np.int32)
    S=csc_matrix((sign,bucket,np.arange(N+1,dtype=np.int32)),shape=(B,N))
    count=np.bincount(bucket,weights=sign,minlength=B)
    x=S@d.x-count[:,None]*means[0];y=S@d.y-count[:,None]*means[1]
    return solve(gram_moments(x,y,N),k)

def measure(fit,pop,ref,e):
    k=K[e]
    lx,ly,_=recovery(ref,fit,k); px,py,_=recovery(pop,fit,k)
    roots=np.square(fit.rho[:k]-SPECTRA[e][:k]).sum() if fit.regular else np.nan
    directions=np.full(5,np.nan)
    if e!="tie5":
        directions[:k]=0
        for root,basis,coef in ((pop.x_root,pop.x_basis,fit.a),(pop.y_root,pop.y_basis,fit.b)):
            v=root@coef[:,:k]
            cos=np.sum(v*basis,axis=0)/np.linalg.norm(v,axis=0)
            directions[:k]+=2*(1-np.minimum(1.,abs(cos)))
    return (lx+ly,px+py,roots,*directions,fit.status)

COLS="N example law k p q rep m0 m method L_full L_pop root_se D1 D2 D3 D4 D5 status final_count pilot_count fallback".split()
def simulate(job, *, common_only=False):
    dpath,e,law,p,r=job
    prefix = "common-" if common_only else ""
    dest=dpath/f"{prefix}{e}-{law}-{p}-{r:03}.csv"
    if dest.exists():return
    rd,r0,rf,rs,*_=rngs(e,law,p,r)
    d,pop=data(e,law,p,rd); k=K[e];cells=[(500, 2000)] if common_only else budgets(e,p)
    u0,u=r0.random(N),rf.random(N)
    h,sign=rs.random(N),2.*rs.integers(0,2,N,dtype=np.int8)-1.
    full=d.fit(k,full=True);ref=reference(full,k)
    if ref is None:raise ValueError("Irregular complete-data target")
    def measures(f):return measure(f,pop,ref,e)
    F=(0.,*measures(full)[1:])
    oracle,reason=scores(d,full,k,"OF")
    if reason:raise ValueError(reason)
    largest=max(a+m for a,m in cells)
    order=np.argpartition(u,largest)[:largest];order=order[np.argsort(u[order])]
    base={}
    for size in {v for a,m in cells for v in (m,a+m)}:
        idx=np.flatnonzero(u<size/N)
        base["U",size]=measures(subfit(d,k,idx)),len(idx)
        base["SRS",size]=measures(subfit(d,k,order[:size])),size
    means=(d.x.mean(axis=0),d.y.mean(axis=0))
    sk={B:measures(sketch(d,k,B,h,sign,means)) for B in {a+m for a,m in cells}}
    rows=[]
    for m0 in sorted({a for a,m in cells}):
        pilot_ids=np.flatnonzero(u0<m0/N);pilot=subfit(d,k,pilot_ids,full=True)
        ss={method:scores(d,pilot,k,method) for method in ("PF","PL")}
        for a,m in cells:
            if a!=m0:continue
            def record(method,val,n,stage=0,why=""):
                rows.append((N,e,law,k,p,30,r,m0,m,method,*val,n,stage,why))
            record("F",F,N);record("CS_B",sk[a+m],0)
            for ext,size in (("m",m),("B",m+m0)):
                for label in ("SRS","U"):record(label+"_"+ext,*base[label,size])
            for method,(s,why) in {**ss,"OF":(oracle,"")}.items():
                pr=bounded(s,N,m);idx=np.flatnonzero(u<pr)
                count = len(pilot_ids) if method != "OF" else 0
                fit = fit_poisson_rows(d, k, idx, pr)
                record(method, measures(fit), len(idx), count, why)
    stage=dest.with_suffix(".tmp")
    pd.DataFrame(rows,columns=COLS).assign(pilot_rule=PILOT_RULE).to_csv(stage,index=False)
    stage.replace(dest)

def timed(d,k,method,rng):
    m0=500;m=2000
    if method=="F":return d.fit(k)
    if method=="CS_B":
        return sketch(d,k,m+m0,rng.random(N),2.*rng.integers(0,2,N,dtype=np.int8)-1.,(d.x.mean(axis=0),d.y.mean(axis=0)))
    if method.startswith("U_") or method.startswith("SRS"):
        size=m if method.endswith("_m") else m+m0
        idx=rng.choice(N,size,replace=False) if method.startswith("SRS") else np.flatnonzero(rng.random(N)<size/N)
        return subfit(d,k,idx)
    pilot_ids = np.flatnonzero(rng.random(N) < m0/N)
    pilot = subfit(d, k, pilot_ids, full=True)
    s,_=scores(d,pilot,k,method);pr=bounded(s,N,m);idx=np.flatnonzero(rng.random(N)<pr)
    return fit_poisson_rows(d, k, idx, pr)

def time_all(out,reps):
    methods=[x for x in METHODS if x!="OF"]
    for r in tqdm(range(1,reps+1),desc="Serial timings",mininterval=40):
        dest=out/f"timing-{r:03}.csv"
        if dest.exists():continue
        rows=[]
        for e in ("rank1","rank5"):
            for p in P:
                rd,order,*streams=rngs(e,"Gaussian",p,r,True)
                d,_=data(e,"Gaussian",p,rd)
                for j in order.permutation(len(methods)):
                    start=perf_counter();fit=timed(d,K[e],methods[j],streams[j]);el=perf_counter()-start
                    rows.append((N,K[e],p,30,500,2000,r,methods[j],el,fit.status))
        tmp=dest.with_suffix(".tmp")
        pd.DataFrame(rows,columns="N k p q m0 m rep method seconds status".split()).assign(pilot_rule=PILOT_RULE).to_csv(tmp,index=False)
        tmp.replace(dest)

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--common-rank2", action="store_true", help="Run the rank-two common budget under both laws")
    cli.add_argument("--out",type=Path,required=True);cli.add_argument("--reps",type=int,default=200)
    cli.add_argument("--jobs",type=int,default=7);cli.add_argument("--timing",action="store_true")
    args=cli.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    check_checkpoints(args.out)
    with threadpool_limits(1):
        if args.timing:time_all(args.out,args.reps)
        else:
            from functools import partial
            scenarios = [("rank2", law, 50) for law in ("Gaussian", "t5")] if args.common_rank2 else list(designs())
            worker = partial(simulate, common_only=args.common_rank2)
            jobs=[(args.out,e,l,p,r) for r in range(1,args.reps+1) for e,l,p in scenarios]
            with ProcessPoolExecutor(args.jobs,initializer=threadpool_limits,initargs=(1,)) as pool:
                for _ in tqdm(pool.map(worker,jobs,chunksize=1),total=len(jobs),mininterval=40):pass
