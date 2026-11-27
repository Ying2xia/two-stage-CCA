"""Weighted moments, unregularized CCA and numerical failure conventions."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, svd

EPS = np.finfo(np.float64).eps


@dataclass
class Moments:
    mean_x: np.ndarray
    mean_y: np.ndarray
    xx: np.ndarray
    xy: np.ndarray
    yy: np.ndarray


@dataclass
class Fit:
    a: np.ndarray
    b: np.ndarray
    status: str = "ok"
    rho: np.ndarray = None
    moments: Moments = None
    cond_x: float = np.nan
    cond_y: float = np.nan
    gap: float = np.nan

    @property
    def regular(self):
        return self.status in ("ok", "iteration_cap")


class WeightedMoments:
    def __init__(self, p, q):
        self.p = p
        self.mean = np.zeros(p + q)
        self.scatter = np.zeros((p + q, p + q))
        self.weight = 0.0

    def add(self, x, y, weights=None):
        n = len(x)
        if not n:
            return
        z = np.column_stack((x, y))
        if weights is None:
            weight = float(n)
            mean = z.mean(axis=0)
            centered = z - mean
            scatter = centered.T @ centered
        else:
            weight = float(weights.sum())
            mean = (weights / weight) @ z
            centered = z - mean
            scatter = centered.T @ (centered * weights[:, None])
        self.merge(weight, mean, scatter)

    def merge(self, weight, mean, scatter):
        """Combine two weighted groups, including the between-group mean shift."""
        delta = mean - self.mean
        total = self.weight + weight
        self.scatter += scatter + (self.weight * weight / total) * np.outer(delta, delta)
        self.mean += (weight / total) * delta
        self.weight = total

    def finish(self):
        p = self.p
        s = self.scatter / self.weight if self.weight else self.scatter
        return Moments(self.mean[:p], self.mean[p:], s[:p, :p], s[:p, p:], s[p:, p:])


def gram_moments(x, y, divisor):
    return Moments(np.zeros(x.shape[1]), np.zeros(y.shape[1]),
                   x.T @ x / divisor, x.T @ y / divisor, y.T @ y / divisor)


def marginal(s):
    values, vectors = eigh((s + s.T) * 0.5, check_finite=True)
    high, low = values[-1], values[0]
    condition = float(high / low) if high > 0 and low > 0 else np.inf
    if high <= 0 or low <= 64 * EPS * len(values) * high:
        return None, None, condition
    root = (vectors * np.sqrt(values)) @ vectors.T
    inverse = (vectors / np.sqrt(values)) @ vectors.T
    return root, inverse, condition


def fallback(p, q, k, status, **details):
    return Fit(np.eye(p, k), np.eye(q, k), status=status, **details)


def solve(moments, k, *, full=False, empty=False):
    p, q = moments.xy.shape
    if not 1 <= k < min(p, q):
        raise ValueError("CCA requires 1 <= k < min(p, q)")
    if empty:
        return fallback(p, q, k, "empty_sample", moments=moments)
    try:
        _, ix, cx = marginal(moments.xx)
        _, iy, cy = marginal(moments.yy)
        details = {"moments": moments, "cond_x": cx, "cond_y": cy}
        if ix is None or iy is None:
            return fallback(p, q, k, "singular_marginal", **details)
        u, rho, vt = svd(ix @ moments.xy @ iy, full_matrices=full, check_finite=True)
        gap = float(rho[k - 1] ** 2 - rho[k] ** 2)
        if gap <= 64 * EPS * max(p, q):
            return fallback(p, q, k, "cutoff_gap", gap=gap, rho=rho, **details)
        a, b = (ix @ u, iy @ vt.T) if full else (ix @ u[:, :k], iy @ vt[:k].T)
        return Fit(a, b, rho=rho, gap=gap, **details)
    except (ValueError, np.linalg.LinAlgError):
        return fallback(p, q, k, "numerical_failure", moments=moments)
