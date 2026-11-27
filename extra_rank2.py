"""Additional rank-two signal structures and proportional dimension at p=90."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from tqdm import tqdm
from threadpoolctl import threadpool_limits
from supplementary_rank2 import simulate, COLUMNS, MODELS, PILOT_RULE
def run(job):
    p,model,rep=job
    return simulate(100000,p,model,rep)
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--jobs',type=int,default=4)
    args=ap.parse_args()
    jobs=[(p,l,i) for i in range(1,201) for p,l in [(50,k) for k in MODELS[2:]]+[(90,k) for k in MODELS[:2]]]
    with ProcessPoolExecutor(args.jobs,initializer=threadpool_limits,initargs=(1,)) as pool:
        result=[row for batch in tqdm(pool.map(run,jobs),total=len(jobs)) for row in batch]
    args.out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(result,columns=COLUMNS).assign(pilot_rule=PILOT_RULE).to_csv(args.out,index=False)
