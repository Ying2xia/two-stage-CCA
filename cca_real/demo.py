"""Small synthetic GEO-shaped files for exercising the entire pipeline."""
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from scipy.io import mmwrite
from scipy.sparse import csr_matrix

from .benchmark import benchmark
from .cohort import prepare
from .experiment import run
from .features import make_folds
from .geo import FILES
from .report import report
from .settings import Design

DEMO_MAIN = Design("main", 14, 10, 3, 72, (48, 64, 96, 144), 96)
DEMO_SMALL = Design("small", 8, 6, 2, 40, (56,), 56)


def write_inputs(raw):
    raw.mkdir(parents=True, exist_ok=True)
    f = {key: raw / filename for key, (_, filename) in FILES.items()}
    rng = np.random.default_rng(3515)
    n = 8 * 120
    z = rng.normal(size=(n, 5))
    donors = np.repeat([f"P{i}" for i in range(1, 9)], 120)
    visits = np.tile(np.repeat([0, 3, 7], 40), 8)
    cells = [f"L{i%4+1}_SYNTHETIC{i:06d}-1" for i in range(n)]
    order = rng.permutation(n)
    for view, d in (("rna", 25), ("adt", 17)):
        log_rates = 1.35 + z @ rng.normal(size=(5, d), scale=0.28)
        values = rng.poisson(np.exp(log_rates))
        row_order = np.arange(n) if view == "rna" else order
        tags = [f"{view.upper()}_{i:03}" for i in range(d)]
        if view == "adt":
            tags[-2:] = ["Mouse-IgG1", "Hashtag-1"]
        with gzip.open(f[f"{view}_matrix"], "wb") as handle:
            mmwrite(handle, csr_matrix(values[row_order].T), symmetry="general")
        with gzip.open(f[f"{view}_barcodes"], "wt") as handle:
            handle.write("\n".join(np.asarray(cells)[row_order]) + "\n")
        with gzip.open(f[f"{view}_features"], "wt") as handle:
            handle.write("\n".join(f"{tag}\t{tag}" for tag in tags) + "\n")
    meta = pd.DataFrame({"donor": donors, "time": visits, "orig.ident": [f"{a}_{b}" for a, b in zip(donors, visits)]},
                        index=cells)
    meta["time"] = meta.time.astype(str)
    meta.iloc[0, meta.columns.get_loc("time")] = ""
    meta.sample(frac=1, random_state=42).to_csv(f["metadata"])
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "ADT and HTO"
    sheet.append(["Feature ID", "Name"])
    sheet.append(["Mouse-IgG1", "Mouse IgG1 Isotype Ctrl"])
    sheet.append(["Hashtag-1", "Hashtag 1"])
    workbook.save(f["panel"])


def demo(output, jobs):
    from argparse import Namespace
    output = Path(output)
    raw, cohort = output / "raw_demo", output / "cohort"
    folds, results, timing = output / "fold_data", output / "results", output / "timing"
    if not cohort.exists():
        write_inputs(raw)
        prepare(Namespace(raw=raw, cohort=cohort, cell_column=None, donor_column=None, visit_column=None,
                          sample_column=None, controls=None, crosswalk=None, entries=257))
    if not folds.exists():
        make_folds(cohort, folds, 96, p=DEMO_MAIN.p, q=DEMO_MAIN.q)
    run(folds, results, reps=2, permutations=9, block=96, jobs=jobs, main=DEMO_MAIN, small=DEMO_SMALL)
    benchmark(folds, timing, reps=1, block=96, selected_folds=[1], design=DEMO_MAIN)
    report(results, output / "report", timing=timing)
