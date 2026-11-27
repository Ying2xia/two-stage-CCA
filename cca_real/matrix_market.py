"""Build on-disk cell-by-feature CSR with bounded scratch memory."""
import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap
from scipy.sparse import csr_matrix
from tqdm import tqdm

from .io_utils import open_text


def triplets(path, shape, block_entries):
    with open_text(path) as handle:
        banner = handle.readline().lower().split()
        if len(banner) != 5 or banner[:3] != ["%%matrixmarket", "matrix", "coordinate"]:
            raise ValueError(f"Expected coordinate Matrix Market in {path}")
        if banner[3] not in ("integer", "real") or banner[4] != "general":
            raise ValueError(f"Expected a general real or integer count matrix in {path}")
        for line in handle:
            if line.strip() and not line.startswith("%"):
                break
        n_features, n_cells, entries = map(int, line.split())
        if (n_features, n_cells) != shape:
            raise ValueError(f"{path.name}: matrix shape {(n_features, n_cells)} != {shape}")
        seen = 0
        reader = pd.read_csv(
            handle, sep=r"\s+", header=None, names=["feature", "cell", "count"],
            dtype={"feature": np.int64, "cell": np.int64, "count": np.float64},
            chunksize=block_entries, comment="%",
        )
        with tqdm(total=entries, unit=" entries", desc=path.name) as progress:
            for frame in reader:
                feature = frame.feature.to_numpy() - 1
                cell = frame.cell.to_numpy() - 1
                if np.any((feature < 0) | (feature >= n_features) | (cell < 0) | (cell >= n_cells)):
                    raise ValueError(f"Out-of-range count coordinate in {path}")
                yield feature, cell, frame["count"].to_numpy()
                seen += len(frame)
                progress.update(len(frame))
        if seen != entries:
            raise ValueError(f"{path.name}: read {seen} entries; header declares {entries}")


def build_csr(path, directory, cell_map, feature_map, n_pairs, block_entries):
    directory.mkdir()
    shape = (len(feature_map), len(cell_map))
    valid = np.ones(n_pairs, dtype=bool)
    totals = np.zeros(n_pairs, dtype=np.float64)
    lengths = np.zeros(n_pairs, dtype=np.int64)

    def retained(check):
        for feature, cell, value in triplets(path, shape, block_entries):
            row = cell_map[cell]
            col = feature_map[feature]
            bad = ~np.isfinite(value) | (value < 0)
            if check:
                valid[row[(row >= 0) & bad]] = False
            keep = (row >= 0) & (col >= 0) & ~bad & (value > 0)
            yield row[keep], col[keep], value[keep]

    for row, _, value in retained(True):
        lengths += np.bincount(row, minlength=n_pairs)
        totals += np.bincount(row, weights=value, minlength=n_pairs)
    offsets = np.r_[0, np.cumsum(lengths)]
    np.save(directory / "indptr.npy", offsets)
    np.save(directory / "totals.npy", totals)
    indices = open_memmap(directory / "indices.npy", "w+", np.int32, shape=(int(offsets[-1]),))
    counts = open_memmap(directory / "data.npy", "w+", np.float64, shape=indices.shape)
    cursor = offsets[:-1].copy()
    for row, col, value in retained(False):
        order = np.argsort(row, kind="stable")
        row = row[order]
        ids, starts, sizes = np.unique(row, return_index=True, return_counts=True)
        positions = np.arange(len(row)) + np.repeat(cursor[ids] - starts, sizes)
        indices[positions] = col[order]
        counts[positions] = value[order]
        cursor[ids] += sizes
    if not np.array_equal(cursor, offsets[1:]):
        raise ValueError(f"Matrix changed while parsing {path}")
    indices.flush()
    counts.flush()
    return valid, totals


class CellCounts:
    def __init__(self, directory, n_features):
        self.indptr = np.load(directory / "indptr.npy", mmap_mode="r")
        self.indices = np.load(directory / "indices.npy", mmap_mode="r")
        self.data = np.load(directory / "data.npy", mmap_mode="r")
        self.totals = np.load(directory / "totals.npy", mmap_mode="r")
        self.n_features = n_features

    def normalized(self, rows):
        lo, hi = int(rows[0]), int(rows[-1]) + 1
        offsets = self.indptr[lo:hi + 1]
        start, stop = int(offsets[0]), int(offsets[-1])
        matrix = csr_matrix(
            (self.data[start:stop], self.indices[start:stop], offsets - start),
            shape=(hi - lo, self.n_features),
        )
        # Slicing makes a writable copy. Matrix Market permits repeated coordinates.
        subset = matrix[rows - lo]
        subset.sum_duplicates()
        scale = 10000.0 / self.totals[rows]
        subset.data *= np.repeat(scale, np.diff(subset.indptr))
        np.log1p(subset.data, out=subset.data)
        return subset
