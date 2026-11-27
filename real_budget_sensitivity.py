"""Paired comparisons of pilot size, final size and allocation at fixed total budget."""

import argparse
import os

for variable in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "1"
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from threadpoolctl import threadpool_limits
from tqdm import tqdm
from cca_real.experiment import rng
from cca_real.metrics import reference, recovery, held_out
from cca_real.training import Training
from cca_real.settings import MAIN
from cca_real.sampling import PILOT_RULE, calibrate, fit_poisson_rows, scores

GRID = {
    1000: (4000, 6000),
    2000: (5000,),
    3000: (4000, 8000, 16000),
    6000: (4000, 8000),
    12000: (4000, 16000),
}
K = MAIN.k


def evaluate(train, test, ref, ids, prob=None):
    fit = fit_poisson_rows(train, K, ids, prob)
    lx, ly, _ = recovery(ref, fit, K)
    info, _ = held_out(fit, *test, K)
    if not fit.regular or info["test_status"] != "ok":
        raise ValueError("Irregular CCA fit")
    return lx + ly, info["q_test"], len(ids)


def run_chunk(task):
    root, fold, first, last = task
    directory = root / f"D{fold}"
    train = Training(directory, MAIN.p, MAIN.q, 4096)
    test = [
        np.load(directory / f"test_{name}.npy", mmap_mode="r")
        for name in ("rna", "adt")
    ]
    rows = []
    with threadpool_limits(1):
        ref = reference(train.fit(K, full=True), K)
        for rep in range(first, last):
            pilot_u = rng(1, fold, 4000, rep, 1).random(train.n)
            final_u = rng(1, fold, 4000, rep, 2).random(train.n)
            uniform = {}
            for m0, sizes in GRID.items():
                mask = pilot_u < m0 / train.n
                initial = train.fit(K, selected=mask, full=True)
                score, reason = scores(train, initial, K, "PF")
                for m in sizes:
                    B = m0 + m
                    prob = calibrate(score, train.n, m)
                    ids = np.flatnonzero(final_u < prob)
                    xs = evaluate(train, test, ref, ids, prob)
                    rows.append((fold, rep, m0, m, B, "PF", *xs, mask.sum(), reason))
                    for method, size in (("U_B", B), ("U_m", m)):
                        if size not in uniform:
                            uniform[size] = evaluate(
                                train,
                                test,
                                ref,
                                np.flatnonzero(final_u < size / train.n),
                            )
                        rows.append(
                            (fold, rep, m0, m, B, method, *uniform[size], 0, "")
                        )
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folds", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=6)
    cli.add_argument(
        "--reps", type=int, default=100, choices=range(2, 101), metavar="2..100"
    )
    cli.add_argument("--existing-fits", type=Path, help="Optional fits.csv from the same final-only run for validation")
    args = cli.parse_args()
    jobs = [
        (args.folds, f, i, min(i + 10, args.reps + 1))
        for i in range(1, args.reps + 1, 10)
        for f in range(1, 9)
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        chunks = list(tqdm(pool.map(run_chunk, jobs), total=len(jobs), unit="chunk"))
    data = pd.DataFrame(
        (row for chunk in chunks for row in chunk),
        columns=[
            "fold",
            "rep",
            "m0",
            "m",
            "B",
            "method",
            "loss_joint",
            "q_test",
            "final_count",
            "pilot_count",
            "fallback",
        ],
    )
    keys = ["fold", "rep", "method"]
    if (
        data.duplicated(keys + ["m0", "m"]).any()
        or len(data) != 8 * args.reps * sum(map(len, GRID.values())) * 3
    ):
        raise ValueError("Incomplete budget grid")
    if args.existing_fits is not None:
        old = pd.read_csv(args.existing_fits, low_memory=False)
        old = old[
            (old.design == "main")
            & (old.m == MAIN.primary)
            & old.method.isin(["PF", "U_B", "U_m"])
            & (old.rep <= args.reps)
        ]
        if "pilot_rule" in old and not old.loc[old.method.eq("PF"), "pilot_rule"].eq(PILOT_RULE).all():
            raise ValueError("Expected final-only PF in the comparison fits")
        joined = data[(data.m0 == MAIN.m0) & (data.m == MAIN.primary)].merge(
            old, on=keys, validate="one_to_one", suffixes=("_new", "_old")
        )
        if len(joined) != 8 * args.reps * 3 or not all(
            np.allclose(joined[k + "_new"], joined[k + "_old"], rtol=1e-8, atol=1e-10)
            for k in ("loss_joint", "q_test", "pilot_count", "final_count")
        ):
            raise ValueError("Primary setting did not reproduce the supplied paired fits")
    args.out.mkdir(exist_ok=True, parents=True)
    data.assign(pilot_rule=data.method.map({"PF": PILOT_RULE})).sort_values(["fold", "m0", "m", "rep", "method"]).to_csv(
        args.out / "budget_replicates.csv.gz", index=False
    )
    rows = []
    for (f, m0, m), frame in data.groupby(["fold", "m0", "m"]):
        for metric in ("loss_joint", "q_test"):
            d = frame.pivot(index="rep", columns="method", values=metric)
            for u in ("U_B", "U_m"):
                diff = d.PF - d[u]
                mean = diff.mean()
                margin = t.ppf(0.975, len(diff) - 1) * diff.sem()
                rows.append(
                    (
                        f,
                        m0,
                        m,
                        m0 + m,
                        metric,
                        u,
                        d.PF.mean(),
                        d[u].mean(),
                        mean,
                        mean - margin,
                        mean + margin,
                        -100 * mean / d[u].mean() if metric == "loss_joint" else np.nan,
                    )
                )
    pd.DataFrame(
        rows,
        columns=[
            "fold",
            "m0",
            "m",
            "B",
            "endpoint",
            "comparator",
            "PF",
            "U",
            "delta",
            "lower",
            "upper",
            "loss_reduction_pct",
        ],
    ).to_csv(args.out / "budget_fold_contrasts.csv", index=False)


if __name__ == "__main__":
    main()
