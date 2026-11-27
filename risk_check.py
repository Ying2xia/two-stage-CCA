"""Predicted conditional risk of pilot-based second-stage allocations."""
from rank_study import data, rngs, subfit, N, M0, bounded
from cca_real.sampling import PILOT_RULE, scores
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from tqdm import tqdm
def one(job):
    law,r=job
    rd,r0,*_=rngs("rank2",law,50,r)
    d,_=data("rank2",law,50,rd)
    u=r0.random(N);full=d.fit(2,full=True)
    s,why=scores(d,full,2,"OF")
    if why:raise ValueError(why)
    squared=s*s
    def pred(sc):
        return (squared@(1./bounded(sc,N,2000)-1))/(N*N)
    oracle,uniform=pred(s),pred(None)
    rows=[]
    for m0 in M0:
        pilot=subfit(d,2,np.flatnonzero(u<m0/N),full=True)
        for method in ("PF","PL","OF","U_m"):
            val=oracle if method=="OF" else uniform
            if method in ("PF","PL"):
                sc,_=scores(d,pilot,2,method);val=pred(sc)
            if val<oracle-1e-12:raise ValueError("Oracle trace exceeded feasible risk")
            rows.append((N,law,50,30,2,m0,2000,r,method,val,val/uniform))
    return rows
if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--jobs",type=int,default=2);cli.add_argument("--reps",type=int,default=200)
    a=cli.parse_args();jobs=[(law,r) for r in range(1,a.reps+1) for law in ("Gaussian","t5")]
    with ProcessPoolExecutor(a.jobs,initializer=threadpool_limits,initargs=(1,)) as pool:
        rows=[v for batch in tqdm(pool.map(one,jobs),total=len(jobs)) for v in batch]
    a.out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows,columns="N law p q k m0 m rep method predicted_L_full ratio_to_uniform".split()).assign(pilot_rule=PILOT_RULE).to_csv(a.out,index=False)
