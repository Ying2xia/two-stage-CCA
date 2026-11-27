"""Training-only ranking, log normalization and frozen hold-out transformation."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap
from tqdm import tqdm

from .io_utils import publish_directory, read_json, write_json
from .matrix_market import CellCounts
from .settings import MAIN, PREVALENCE


def batches(length, block):
    for start in range(0, length, block):
        yield slice(start, min(start + block, length))


def training_statistics(counts, rows, block):
    p = counts.n_features
    prevalence = np.zeros(p, dtype=np.int64)
    mean = np.zeros(p)
    m2 = np.zeros(p)
    size = 0
    for batch in batches(len(rows), block):
        values = counts.normalized(rows[batch])
        n = values.shape[0]
        cols = values.indices
        present = np.bincount(cols, minlength=p)
        local_mean = np.bincount(cols, weights=values.data, minlength=p) / n
        local_m2 = np.bincount(cols, weights=(values.data - local_mean[cols]) ** 2, minlength=p)
        local_m2 += (n - present) * local_mean ** 2
        difference = local_mean - mean
        m2 += local_m2 + difference ** 2 * (size * n / (size + n))
        mean += difference * (n / (size + n))
        prevalence += present
        size += n
    return prevalence / size, mean, m2 / size


def rank_features(counts, all_features, train, limit, block):
    prevalence, mean, variance = training_statistics(counts, train, block)
    candidates = [i for i in np.flatnonzero((prevalence >= PREVALENCE) & (variance > 0))]
    candidates.sort(key=lambda i: (-variance[i], all_features.iloc[i].feature_id.encode()))
    if len(candidates) < limit:
        return None, len(candidates)
    chosen = candidates[:limit]
    features = all_features.iloc[chosen].copy()
    features["count_column"] = chosen
    features["training_prevalence"] = prevalence[chosen]
    features["training_log_mean"] = mean[chosen]
    features["training_log_variance"] = variance[chosen]
    features["training_log_sd"] = np.sqrt(variance[chosen])
    return features, len(candidates)


def transform(counts, rows, selected, output, block):
    columns = selected.count_column.to_numpy()
    mean = selected.training_log_mean.to_numpy()
    scale = selected.training_log_sd.to_numpy()
    z = open_memmap(output, "w+", dtype=np.float64, shape=(len(rows), len(columns)))
    for batch in batches(len(rows), block):
        normalized = counts.normalized(rows[batch])[:, columns].toarray()
        z[batch] = (normalized - mean) / scale
        if not np.isfinite(z[batch]).all():
            raise ValueError(f"Frozen transformation generated nonfinite values in {output}")
    z.flush()


def make_folds(cohort, output, block, p=MAIN.p, q=MAIN.q):
    cohort = Path(cohort)
    output = Path(output)
    meta = pd.read_csv(cohort / "cells.csv", dtype={"donor": str}, keep_default_na=False)
    donors = sorted(meta.donor.unique(), key=str.encode)
    if len(donors) != 8:
        raise ValueError(f"Expected eight eligible donors; found {donors}")
    views = {}
    for view in ("rna", "adt"):
        feature_list = pd.read_csv(cohort / f"{view}_features.csv", dtype=str, keep_default_na=False)
        views[view] = (feature_list, CellCounts(cohort / view, len(feature_list)))
    with publish_directory(output) as stage:
        rows = []
        for j, test_donor in enumerate(tqdm(donors, desc="Training-only features"), start=1):
            reserved_donor = donors[j % len(donors)]
            train = meta[~meta.donor.isin([test_donor, reserved_donor])]
            test = meta[meta.donor.eq(test_donor)]
            reserved = meta[meta.donor.eq(reserved_donor)]
            folder = stage / f"D{j}"
            folder.mkdir()
            info = {
                "fold": j, "test_donor": test_donor, "reserved_donor": reserved_donor,
                "n_test": len(test), "n_train": len(train), "n_reserved": len(reserved),
                **{f"day_{d}": int(test.visit.eq(d).sum()) for d in (0, 3, 7)},
                "unknown_visit": int(test.visit.lt(0).sum()), "feature_status": "ok",
                "train_donors": [d for d in donors if d not in (test_donor, reserved_donor)],
                "csr_rows_per_block": block,
            }
            start = time.perf_counter()
            selected = {}
            for view, limit in (("rna", p), ("adt", q)):
                feature_list, counts = views[view]
                feat, n_candidates = rank_features(counts, feature_list, train.csr_row.to_numpy(), limit, block)
                info[f"{view}_candidates"] = n_candidates
                selected[view] = feat
            if any(value is None for value in selected.values()):
                info["feature_status"] = "insufficient_eligible_features"
            else:
                for view, (_, counts) in views.items():
                    transform(counts, train.csr_row.to_numpy(), selected[view], folder / f"train_{view}.npy", block)
            info["training_preprocess_s"] = time.perf_counter() - start
            info["training_preprocess_view_passes"] = 4 if info["feature_status"] == "ok" else 2
            if info["feature_status"] == "ok":
                for view, (_, counts) in views.items():
                    feat = selected[view]
                    feat.to_csv(folder / f"{view}_ranking.csv", index=False)
                    for split, cells in (("reserved", reserved), ("test", test)):
                        transform(counts, cells.csr_row.to_numpy(), feat, folder / f"{split}_{view}.npy", block)
                np.save(folder / "test_visit.npy", test.visit.to_numpy())
            write_json(folder / "fold.json", info)
            rows.append(info)
        pd.DataFrame(rows).to_csv(stage / "table5_cohort.csv", index=False)
        pd.DataFrame({"fold_alias": [f"D{j}" for j in range(1, 9)], "donor": donors}).to_csv(
            stage / "donor_crosswalk.csv", index=False
        )
        write_json(stage / "manifest.json", {"cohort": read_json(cohort / "manifest.json"), "p": p, "q": q})
