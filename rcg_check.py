"""Full-data iterative CCA at the common rank-two setting."""
from pathlib import Path
import argparse
from rank_study import N, SEED, data
from cca_real.rcg import rcg
from cca_real.metrics import reference, recovery
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

def run():
    rows = []
    for rep in range(1, 11):
        streams = np.random.SeedSequence([SEED,4141,N,rep]).spawn(12)
        train,_ = data("rank2","Gaussian",50,np.random.default_rng(streams[0]))
        full = reference(train.fit(2,full=True),2)
        result = rcg(train,2,2500,np.random.default_rng(streams[11]))
        lx,ly,_ = recovery(full,result.fit,2)
        rows.append((N,rep,result.fit.status,result.iterations,result.gradient_ratio,lx+ly))
    return pd.DataFrame(rows,columns=["N","rep","status","iterations","gradient_ratio","L_full"])

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    path=parser.parse_args().out
    path.parent.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(1):
        run().to_csv(path,index=False)
