"""Blockwise access shared by statistical runs and fresh timing workers."""
from pathlib import Path

import numpy as np

from .cca import WeightedMoments, solve
from .features import batches


class Training:
    def __init__(self, fold, p, q, block):
        fold = Path(fold)
        self.x = np.load(fold / "train_rna.npy", mmap_mode="r")[:, :p]
        self.y = np.load(fold / "train_adt.npy", mmap_mode="r")[:, :q]
        self.n, self.p, self.q = len(self.x), p, q
        if len(self.y) != self.n or self.x.shape[1] != p or self.y.shape[1] != q:
            raise ValueError(f"Training data dimensions do not match the design at {fold}")
        self.block = block
        self.scans = {}

    def blocks(self, purpose):
        self.scans[purpose] = self.scans.get(purpose, 0) + 1
        for ix in batches(self.n, self.block):
            yield ix, self.x[ix], self.y[ix]

    def fit(self, k, *, selected=None, inverse=None, purpose="full", full=False):
        moments = WeightedMoments(self.p, self.q)
        for ix, x, y in self.blocks(purpose):
            if selected is None:
                moments.add(x, y)
            else:
                include = selected[ix]
                weights = inverse[ix][include] if inverse is not None else None
                moments.add(x[include], y[include], weights)
        return solve(moments.finish(), k, full=full, empty=moments.weight == 0)
