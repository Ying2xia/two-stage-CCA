"""One timed fit, with imports and external evaluation measured separately."""
from time import perf_counter

START = perf_counter()

import json
import os
import platform
import sys

import numpy as np
import scipy
from threadpoolctl import threadpool_info, threadpool_limits

from .experiment import rng, run_method
from .io_utils import rss_mib
from .metrics import Reference, recovery
from .settings import Design
from .training import Training
from .sampling import PILOT_RULE


def main():
    task = json.loads(sys.argv[1])
    fold, rep, method, m = (task[key] for key in ("fold", "rep", "method", "m"))
    design = Design(**task["design"])
    with threadpool_limits(limits=1):
        libraries = threadpool_info()
        imports = perf_counter() - START
        start = perf_counter()
        training = Training(task["fold_dir"], design.p, design.q, task["block"])
        uniforms = rng(15, fold, rep, 2).random(training.n) if method in ("PF", "PL", "U_B", "U_m") else None
        result = run_method(
            method, training, design, m, uniforms, rng(15, fold, rep, 1), rng(15, fold, rep, 3),
        )
        elapsed = perf_counter() - start
        rss = rss_mib()
        scans = sum(training.scans.values())
        end_to_end = imports + task["preprocess_s"] + elapsed
        evaluation_start = perf_counter()
        with np.load(task["reference"]) as data:
            if data.files:
                reference = Reference(*[data[key] for key in ("x_root", "y_root", "x_basis", "y_basis")])
                lx, ly, _ = recovery(reference, result.fit, design.k)
                if method == "F" and result.fit.regular:
                    lx = ly = 0.0
            else:
                lx = ly = np.nan
        evaluation = perf_counter() - evaluation_start
    logs = vars(result).copy()
    del logs["fit"]
    response = {
        "fold": fold, "rep": rep, "method": method, "order": task["order"],
        "pilot_rule": PILOT_RULE if method in ("PF", "PL") else "", "m_design": m, "B_design": design.m0 + m,
        "import_s": imports, "training_preprocess_s": task["preprocess_s"], "fit_s": elapsed,
        "end_to_end_s": end_to_end, "external_eval_s": evaluation, "rss_mib": rss,
        "method_feature_passes": scans, "scan_breakdown": json.dumps(training.scans, sort_keys=True),
        "preprocessing_view_passes": task["preprocess_passes"],
        "temporary_disk_mib": 0.0, "status": result.fit.status,
        "fit_regular": result.fit.regular, "loss_x": lx, "loss_y": ly,
        "pair_rows_per_block": task["block"], "cache_policy": "warm_prepared_fold",
        "python": platform.python_version(), "system": platform.platform(),
        "machine": platform.machine(), "logical_cpus": os.cpu_count(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "numpy_blas": json.dumps(getattr(np.__config__, "CONFIG", {}).get("Build Dependencies", {}).get("blas", {})),
        "blas": json.dumps(libraries),
        **logs,
    }
    print(json.dumps({key: None if isinstance(value, float) and not np.isfinite(value) else value
                      for key, value in response.items()}, allow_nan=False))


if __name__ == "__main__":
    main()
