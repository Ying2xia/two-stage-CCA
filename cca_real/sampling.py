"""Poisson pilots, joint projector influence, leverage and bounded allocation."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .cca import WeightedMoments, marginal, solve
from .settings import GAMMA


@dataclass
class MethodResult:
    fit: object
    pilot_count: int = 0
    final_count: int = 0
    union_count: int = 0
    sketch_rows: int = 0
    pilot_fallback: str = ""
    probability_min: float = np.nan
    probability_max: float = np.nan
    probability_sum: float = np.nan
    floor_count: int = 0
    certainty_count: int = 0
    score_bytes: int = 0
    iterations: int = 0
    gradient_ratio: float = np.nan


def influence(x, y, fit, k):
    """Equations (2.12), (2.14)–(2.17), with zero padding on the missing side."""
    steps = max(fit.a.shape[1], fit.b.shape[1])
    xi = np.zeros((len(x), steps))
    eta = np.zeros_like(xi)
    xi[:, :fit.a.shape[1]] = (x - fit.moments.mean_x) @ fit.a
    eta[:, :fit.b.shape[1]] = (y - fit.moments.mean_y) @ fit.b
    rho = np.zeros(steps)
    rho[:len(fit.rho)] = fit.rho
    ex = xi[:, :k] - eta[:, :k] * rho[:k]
    ey = eta[:, :k] - xi[:, :k] * rho[:k]
    squares = np.zeros(len(x))
    for j in range(k):
        null = slice(k, fit.a.shape[1])
        hx = (rho[j] * xi[:, null] * ey[:, j, None] +
              rho[null] * eta[:, null] * ex[:, j, None]) / (rho[j] ** 2 - rho[null] ** 2)
        null = slice(k, fit.b.shape[1])
        hy = (rho[j] * eta[:, null] * ex[:, j, None] +
              rho[null] * xi[:, null] * ey[:, j, None]) / (rho[j] ** 2 - rho[null] ** 2)
        squares += np.einsum("ij,ij->i", hx, hx) + np.einsum("ij,ij->i", hy, hy)
    return np.sqrt(2 * squares)


def scores(training, fit, k, method):
    if method in ("PF", "OF"):
        if not fit.regular:
            return None, fit.status

        def compute(x, y):
            return influence(x, y, fit, k)

    else:
        if fit.status == "empty_sample":
            return None, fit.status
        _, ix, _ = marginal(fit.moments.xx)
        _, iy, _ = marginal(fit.moments.yy)
        if ix is None or iy is None:
            return None, "singular_marginal"

        def compute(x, y):
            a = (x - fit.moments.mean_x) @ ix
            b = (y - fit.moments.mean_y) @ iy
            return (np.einsum("ij,ij->i", a, a) / training.p +
                    np.einsum("ij,ij->i", b, b) / training.q)

    output = np.empty(training.n)
    for batch, x, y in training.blocks("score_all"):
        output[batch] = compute(x, y)
    if not np.isfinite(output).all():
        return None, "nonfinite_scores"
    if not np.any(output > 0):
        return None, "zero_scores"
    return output, ""


def calibrate(score, n, m, gamma=GAMMA):
    if not 0 < m < n or not 0 < gamma < 1:
        raise ValueError("Budget and probability floor must satisfy 0 < m < N and 0 < gamma < 1")
    floor = gamma * m / n
    if score is None or not np.any(score > 0):
        return np.full(n, m / n)
    if score.shape != (n,) or not np.isfinite(score).all() or np.any(score < 0):
        raise ValueError("Inclusion scores must be finite and nonnegative")
    positive = score > 0
    n_positive = int(positive.sum())
    capacity = n_positive + (n - n_positive) * floor
    if capacity <= m:
        output = np.ones(n)
        output[~positive] = (m - n_positive) / (n - n_positive)
        return output
    # Solve in log scale so tiny positive scores and clipping do not lose the bracket.
    logs = np.full(n, -np.inf)
    logs[positive] = np.log(score[positive])
    log_floor = np.log(floor)

    def allocate(log_scale):
        return np.exp(np.clip(logs + log_scale, log_floor, 0.0))

    lower = log_floor - logs[positive].max() - 1.0
    upper = -logs[positive].min() + 1.0
    root = brentq(lambda value: allocate(value).sum() - m, lower, upper, xtol=1e-13)
    probability = np.clip(allocate(root), floor, 1.0)
    if abs(probability.sum() - m) > 5e-11 * m:
        raise ArithmeticError("Probability calibration missed the expected final size")
    return probability


def pilot(training, design, rng):
    selected = rng.random(training.n) < design.m0 / training.n
    fit = training.fit(design.k, selected=selected, purpose="pilot", full=True)
    return fit, selected


PILOT_RULE = "final_only"


def fit_poisson_rows(training, k, ids, prob=None):
    """Fit CCA to selected rows, using normalized inverse probabilities when supplied."""
    moments = WeightedMoments(training.p, training.q)
    weights = None if prob is None else 1.0 / prob[ids]
    moments.add(training.x[ids], training.y[ids], weights)
    return solve(moments.finish(), k, empty=moments.weight == 0)


def poisson(training, k, m, uniforms, *, score=None, selected_pilot=None, fallback_reason=""):
    """Fit on the final-stage draws. The pilot mask only supplies sample counts."""
    prob = calibrate(score, training.n, m)
    selected = uniforms < prob
    fit = training.fit(k, selected=selected, inverse=1.0 / prob, purpose="final_selection")
    pilot_count = int(selected_pilot.sum()) if selected_pilot is not None else 0
    final = int(selected.sum())
    union = int(np.count_nonzero(selected | selected_pilot)) if selected_pilot is not None else final
    return MethodResult(
        fit=fit, pilot_count=pilot_count, final_count=final, union_count=union,
        pilot_fallback=fallback_reason, probability_min=float(prob.min()),
        probability_max=float(prob.max()), probability_sum=float(prob.sum()),
        floor_count=int(np.count_nonzero(prob == GAMMA * m / training.n)),
        certainty_count=int(np.count_nonzero(prob == 1)), score_bytes=score.nbytes if score is not None else 0,
    )
