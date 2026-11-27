"""Common-metric training error, hold-out association and stability."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import svdvals
from scipy.stats import t

from .cca import marginal


@dataclass
class Reference:
    x_root: np.ndarray
    y_root: np.ndarray
    x_basis: np.ndarray
    y_basis: np.ndarray


def reference(fit, k):
    if not fit.regular:
        return None
    x_root, _, _ = marginal(fit.moments.xx)
    y_root, _, _ = marginal(fit.moments.yy)
    return Reference(x_root, y_root, orth(x_root @ fit.a[:, :k]), orth(y_root @ fit.b[:, :k]))


def orth(w):
    return np.linalg.qr(w, mode="reduced")[0]


def recovery(ref, fit, k):
    if ref is None:
        return np.nan, np.nan, None
    x, y = orth(ref.x_root @ fit.a[:, :k]), orth(ref.y_root @ fit.b[:, :k])
    kx = 2 * k - 2 * np.linalg.norm(ref.x_basis.T @ x, "fro") ** 2
    ky = 2 * k - 2 * np.linalg.norm(ref.y_basis.T @ y, "fro") ** 2
    # Preserve the evaluated rank-k projector even when it is the fallback.
    return max(0.0, kx), max(0.0, ky), (x @ x.T, y @ y.T)


def standardized_scores(x, y, *, center):
    if len(x) < 2:
        return None, "fewer_than_two_cells"
    if center:
        x, y = x - x.mean(axis=0), y - y.mean(axis=0)
    denominator = len(x) - 1
    _, ix, _ = marginal(x.T @ x / denominator)
    _, iy, _ = marginal(y.T @ y / denominator)
    if ix is None or iy is None:
        return None, "singular_test_score_marginal"
    return (x @ ix, y @ iy), "ok"


def association(scores):
    x, y = scores
    return float(np.clip(svdvals(x.T @ y / (len(x) - 1)).mean(), 0, 1))


def held_out(fit, test_x, test_y, k, visits=None, permutation_seed=None, permutations=0):
    info = {
        "q_test": np.nan, "test_status": "training_fit_failed", "q_within": np.nan,
        "within_status": "training_fit_failed" if visits is not None else "not_requested",
    }
    if not fit.regular:
        return info, []
    x = test_x @ fit.a[:, :k]
    y = test_y @ fit.b[:, :k]
    scores, info["test_status"] = standardized_scores(x, y, center=True)
    if scores is not None:
        info["q_test"] = association(scores)
    if visits is None:
        return info, []
    x_parts, y_parts, sizes = [], [], []
    for day in (0, 3, 7):
        visit = visits == day
        size = int(visit.sum())
        if size >= 2:
            xv, yv = x[visit], y[visit]
            x_parts.append(xv - xv.mean(axis=0))
            y_parts.append(yv - yv.mean(axis=0))
            sizes.append(size)
    if not sizes:
        info["within_status"] = "no_visit_with_two_cells"
        return info, []
    residuals, info["within_status"] = standardized_scores(
        np.concatenate(x_parts), np.concatenate(y_parts), center=False,
    )
    if residuals is None:
        return info, []
    observed = association(residuals)
    info["q_within"] = observed
    if permutation_seed is None or permutations <= 0:
        return info, []
    aligned_x, aligned_y = residuals
    offsets = np.r_[0, np.cumsum(sizes)]
    rng = np.random.default_rng(permutation_seed)
    null = []
    for _ in range(permutations):
        permutation = np.concatenate([rng.permutation(b - a) + a
                                      for a, b in zip(offsets[:-1], offsets[1:])])
        null.append(association((aligned_x, aligned_y[permutation])))
    info["q_permutation_median"] = float(np.median(null))
    info["q_within_minus_median"] = observed - info["q_permutation_median"]
    return info, null


def participation(s, basis):
    covariance = s @ basis
    root = np.linalg.cholesky(basis.T @ covariance)
    scaled = np.linalg.solve(root, covariance.T)
    return np.clip((scaled ** 2).sum(axis=0) / s.diagonal(), 0, 1)


def interval(values):
    valid = np.asarray(values, dtype=float)
    valid = valid[np.isfinite(valid)]
    n = len(valid)
    avg = float(valid.mean()) if n else np.nan
    half = float(t.ppf(0.975, n - 1) * valid.std(ddof=1) / np.sqrt(n)) if n >= 2 else np.nan
    return {"n": n, "mean": avg, "lower": avg - half, "upper": avg + half}


def stability(projectors):
    n = len(projectors)
    if n < 2:
        return np.nan, np.nan
    # Pair sums and all delete-one estimates without constructing a distances matrix.
    rows = np.stack([np.concatenate([view.ravel() for view in pair]) for pair in projectors])
    sum_vector = rows.sum(axis=0)
    norms = np.einsum("ij,ij->i", rows, rows)
    sum_distances = n * norms.sum() - np.dot(sum_vector, sum_vector)
    estimate = max(0.0, sum_distances / (n * (n - 1) / 2))
    if n < 3:
        return estimate, np.nan
    involving_each = n * norms + norms.sum() - 2 * (rows @ sum_vector)
    leave_one_out = (sum_distances - involving_each) / ((n - 1) * (n - 2) / 2)
    se = np.sqrt((n - 1) / n * np.sum((leave_one_out - leave_one_out.mean()) ** 2))
    return estimate, float(se)
