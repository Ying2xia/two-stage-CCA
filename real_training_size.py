"""Nested training-pool sensitivity for the GSE164378 donor experiment."""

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
from copy import copy
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from tqdm import tqdm
from cca_real.experiment import rng
from cca_real.metrics import held_out, recovery, reference
from cca_real.sampling import PILOT_RULE, poisson, scores
from cca_real.settings import MAIN
from cca_real.training import Training

M, K, M0 = MAIN.primary, MAIN.k, MAIN.m0
METHODS = ("PF", "U_m", "U_B")
COLS = ["fold", "rep", "pool", "n_train", "method", "loss_joint", "q_test"]


def run_fold(task):
    folders, fold, repetitions = task
    train = Training(folders / f"D{fold}", MAIN.p, MAIN.q, 4096)
    test_x, test_y = [
        np.load(folders / f"D{fold}" / f"test_{v}.npy", mmap_mode="r")
        for v in ("rna", "adt")
    ]
    rows = []
    with threadpool_limits(1):
        full_ref = reference(train.fit(K, full=True), K)
        for rep in range(1, repetitions + 1):
            subset = rng(419, fold, rep).permutation(train.n)
            pilot_u = rng(1, fold, M, rep, 1).random(train.n)
            final_u = rng(1, fold, M, rep, 2).random(train.n)
            for size in (50000, 100000, "full"):
                n = train.n if size == "full" else size
                if size == "full":
                    reduced, ref, ids = train, full_ref, slice(None)
                else:
                    ids = np.sort(subset[:n])
                    reduced = copy(train)
                    reduced.x, reduced.y, reduced.n = train.x[ids], train.y[ids], n
                    reduced.scans = {}
                    ref = reference(reduced.fit(K, full=True), K)
                selected_pilot = pilot_u[ids] < M0 / n
                pilot = reduced.fit(K, selected=selected_pilot, full=True)
                score, reason = scores(reduced, pilot, K, "PF")
                if ref is None:
                    raise ValueError(f"Invalid reference for fold {fold}, repetition {rep}, N={n}")
                for method in METHODS:
                    budget = M + M0 if method == "U_B" else M
                    result = poisson(
                        reduced,
                        K,
                        budget,
                        final_u[ids],
                        score=score if method == "PF" else None,
                        selected_pilot=selected_pilot if method == "PF" else None,
                        fallback_reason=reason if method == "PF" else "",
                    )
                    lx, ly, _ = recovery(ref, result.fit, K)
                    transfer, _ = held_out(result.fit, test_x, test_y, K)
                    if not result.fit.regular or transfer["test_status"] != "ok":
                        raise ValueError((fold, rep, n, method))
                    rows.append(
                        (fold, rep, str(size), n, method, lx + ly, transfer["q_test"])
                    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument(
        "--reps", type=int, default=100, choices=range(1, 101), metavar="1..100"
    )
    args = parser.parse_args()
    tasks = [(args.folds, f, args.reps) for f in range(1, 9)]
    with ProcessPoolExecutor(args.jobs) as pool:
        chunks = list(tqdm(pool.map(run_fold, tasks), total=8, unit="fold"))
    data = pd.DataFrame((v for group in chunks for v in group), columns=COLS)
    key = ["fold", "rep", "pool", "method"]
    if (
        len(data) != 8 * args.reps * 3 * 3
        or data.duplicated(key).any()
        or not np.isfinite(data[["loss_joint", "q_test"]]).all().all()
    ):
        raise ValueError("Incomplete sensitivity grid")
    args.out.mkdir(parents=True, exist_ok=True)
    data.assign(pilot_rule=data.method.map({"PF": PILOT_RULE})).sort_values(key).to_csv(
        args.out / "training_size_replicates.csv.gz", index=False
    )
    means = (
        data.groupby(["fold", "pool", "method"])
        .agg(
            n_train=("n_train", "first"),
            repetitions=("rep", "size"),
            loss_joint=("loss_joint", "mean"),
            q_test=("q_test", "mean"),
        )
        .reset_index()
    )
    means.to_csv(args.out / "training_size_fold_means.csv", index=False)


if __name__ == "__main__":
    main()
