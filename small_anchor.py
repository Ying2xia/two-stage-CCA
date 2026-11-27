"""The 20-by-12 rank-two simulation counterpart to the donor-analysis budget."""
from concurrent.futures import ProcessPoolExecutor
import argparse
from pathlib import Path
import os
for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np
import pandas as pd
from tqdm import tqdm
from threadpoolctl import threadpool_limits
from rank_study import N, SEED, data, subfit, measure, sketch, COLS, bounded
from cca_real.metrics import reference
from cca_real.sampling import PILOT_RULE, fit_poisson_rows, scores

def one(job):
    law,r=job
    streams=np.random.SeedSequence([SEED,829,N,4,int(law=="t5"),20,12,r]).spawn(4)
    rd,r0,rf,rs=map(np.random.default_rng,streams)
    d,pop=data("rank2",law,20,rd,12)
    k,m0,m=2,128,512
    u0,u=r0.random(N),rf.random(N)
    full=d.fit(k,full=True);ref=reference(full,k)
    ids0=np.flatnonzero(u0<m0/N);pilot=subfit(d,k,ids0,full=True)
    S=m0+m
    short=np.argpartition(u,S)[:S];order=short[np.argsort(u[short])]
    rows=[]
    def add(key,fit,size,stage=0,why=""):
        metrics=measure(fit,pop,ref,"rank2")
        if key=="F":metrics=(0.,*metrics[1:])
        rows.append((N,"small",law,k,20,12,r,m0,m,key,*metrics,size,stage,why))
    add("F",full,N)
    for label,size in (("m",m),("B",S)):
        idx=np.flatnonzero(u<size/N)
        add("U_"+label,subfit(d,k,idx),len(idx))
        add("SRS_"+label,subfit(d,k,order[:size]),size)
    sk=sketch(d,k,S,rs.random(N),2.*rs.integers(0,2,N,dtype=np.int8)-1.,(d.x.mean(axis=0),d.y.mean(axis=0)))
    add("CS_B",sk,0)
    for key in ("PF","PL","OF"):
        s,why=scores(d,full if key=="OF" else pilot,k,key)
        pr=bounded(s,N,m);idx=np.flatnonzero(u<pr)
        count = len(ids0) if key != "OF" else 0
        fit = fit_poisson_rows(d, k, idx, pr)
        add(key, fit, len(idx), count, why)
    return rows
if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True); cli.add_argument("--reps",type=int,default=200);cli.add_argument("--jobs",type=int,default=2)
    a=cli.parse_args();jobs=[(l,r) for r in range(1,a.reps+1) for l in ("Gaussian","t5")]
    with ProcessPoolExecutor(a.jobs,initializer=threadpool_limits,initargs=(1,)) as pool:
        rows=[v for batch in tqdm(pool.map(one,jobs,chunksize=2),total=len(jobs)) for v in batch]
    a.out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows,columns=COLS).assign(pilot_rule=PILOT_RULE).to_csv(a.out,index=False)
