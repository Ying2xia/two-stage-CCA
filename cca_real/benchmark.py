"""Run the paper's serial, randomized, fresh-process timing protocol."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from .experiment import rng
from .io_utils import read_json, single_thread_env, write_json
from .metrics import reference
from .settings import MAIN, TIMED_METHODS
from .training import Training
from .sampling import PILOT_RULE


def warm_pages(directory):
    for view in ("rna", "adt"):
        with open(directory / f"train_{view}.npy", "rb") as handle:
            while handle.read(8 * 1024 * 1024):
                pass


def benchmark(folds, output, reps, block, selected_folds=None, design=MAIN):
    folds, output = Path(folds).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    setting = {**vars(design), "final_sizes": list(design.final_sizes)}
    config = {"pilot_rule": PILOT_RULE, "folds": str(folds), "timing_reps": reps, "block": block, "design": setting,
              "cache_policy": "warm_prepared_fold", "feature_source": read_json(folds / "manifest.json")}
    manifest = output / "benchmark.json"
    if manifest.exists() and config != read_json(manifest):
        raise ValueError("Benchmark configuration changed. Use a new --out directory.")
    if not manifest.exists():
        write_json(manifest, config)
    for fold in selected_folds or range(1, 9):
        directory = folds / f"D{fold}"
        info = read_json(directory / "fold.json")
        if info["feature_status"] != "ok" or design.primary + design.m0 >= info["n_train"]:
            continue
        path = output / f"D{fold}.csv"
        done = pd.read_csv(path).to_dict("records") if path.exists() else []
        completed = {(entry["method"], int(entry["rep"])) for entry in done}
        specs = [(method, i) for method in TIMED_METHODS for i in range(1, reps + 1)]
        order = rng(16, fold).permutation(len(specs))
        if len(completed) == len(specs):
            continue
        with tempfile.TemporaryDirectory() as scratch, threadpool_limits(limits=1):
            training = Training(directory, design.p, design.q, block)
            target = reference(training.fit(design.k), design.k)
            ref_path = Path(scratch) / "reference.npz"
            np.savez(ref_path, **(vars(target) if target else {}))
            for position, i in enumerate(tqdm(order, desc=f"D{fold} timing"), start=1):
                method, rep = specs[i]
                if (method, rep) in completed:
                    continue
                task = {
                    "order": position, "fold": fold, "rep": rep, "method": method,
                    "m": design.primary, "design": setting, "block": block, "fold_dir": str(directory),
                    "reference": str(ref_path), "preprocess_s": info["training_preprocess_s"],
                    "preprocess_passes": info["training_preprocess_view_passes"],
                }
                warm_pages(directory)
                result = subprocess.run(
                    [sys.executable, "-m", "cca_real.benchmark_worker", json.dumps(task)],
                    env=single_thread_env(), capture_output=True, text=True, check=False,
                )
                if result.returncode:
                    raise RuntimeError(f"Timing worker failed on D{fold} {method} repetition {rep}:\n{result.stderr}")
                warnings = [line.split("Warning: ", 1)[1] for line in result.stderr.splitlines()
                            if "Warning: " in line]
                done.append({**json.loads(result.stdout), "runtime_warnings": json.dumps(warnings)})
                temp = path.with_suffix(".tmp")
                pd.DataFrame(done).sort_values("order").to_csv(temp, index=False)
                temp.replace(path)
