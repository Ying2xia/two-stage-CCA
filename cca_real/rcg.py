"""CountSketch-preconditioned Riemannian CG for zero-ridge CCA."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_sylvester, solve_triangular

from .cca import Fit, fallback, gram_moments, solve
from .sampling import MethodResult
from .sketches import count_sketch, means


@dataclass
class State:
    """Coefficients, full marginal products, and full cross products."""
    w: tuple
    s: tuple
    c: tuple


def sym(x):
    return (x + x.T) * 0.5


def combine(left, right, scale):
    return State(*(tuple(a + scale * b for a, b in zip(x, y))
                   for x, y in zip((left.w, left.s, left.c), (right.w, right.s, right.c))))


def gram_qr(state):
    rx, ry = [solve_triangular(cholesky(sym(w.T @ s)), np.eye(w.shape[1]))
              for w, s in zip(state.w, state.s)]
    return State(
        (state.w[0] @ rx, state.w[1] @ ry), (state.s[0] @ rx, state.s[1] @ ry),
        (state.c[0] @ ry, state.c[1] @ rx)
    )


class Geometry:
    def __init__(self, training, n_weights, sketch, mx, my):
        self.t = training
        self.weights = n_weights
        self.sketch = (sketch.xx, sketch.yy)
        self.factor = tuple(cho_factor(m) for m in self.sketch)
        self.mx = mx
        self.my = my

    def state(self, w):
        sx, sy = (np.zeros_like(a) for a in w)
        cx, cy = np.zeros_like(sx), np.zeros_like(sy)
        for _, x, y in self.t.blocks("rcg_products"):
            x, y = x - self.mx, y - self.my
            u, v = x @ w[0], y @ w[1]
            sx += x.T @ u
            sy += y.T @ v
            cx += x.T @ v
            cy += y.T @ u
        n = self.t.n
        return State(w, (sx / n, sy / n), (cx / n, cy / n))

    def caches(self, state):
        return [cho_solve(factor, sa) for factor, sa in zip(self.factor, state.s)]

    def project(self, state, caches, values):
        projected = []
        for vector, w, sa, m_inv_sa in zip(values, state.w, state.s, caches):
            metric_gram = sym(sa.T @ m_inv_sa)
            normal = sym(sa.T @ vector)
            correction = solve_sylvester(metric_gram, metric_gram, 2 * normal)
            projected.append(vector - m_inv_sa @ sym(correction))
        return tuple(projected)

    def gradient(self, state, caches):
        ambient = tuple(cho_solve(factor, c * self.weights) for factor, c in zip(self.factor, state.c))
        return self.project(state, caches, ambient)

    def objective(self, state):
        return float(np.sum(self.weights * np.einsum("ij,ij->j", state.w[0], state.c[0])))

    def inner(self, first, second):
        return sum(float(np.sum(a * (m @ b))) for a, b, m in zip(first, second, self.sketch))


def rcg(training, k, budget, rng, max_iterations=500):
    mx, my = means(training)
    x_sketch, y_sketch = count_sketch(training, budget, rng, mx, my)
    sketched = gram_moments(x_sketch, y_sketch, training.n)
    start = solve(sketched, k)
    if not start.regular:
        start.status = f"rcg_sketch_{start.status}"
        return MethodResult(start, sketch_rows=budget)
    iteration, ratio = 0, np.nan
    try:
        geometry = Geometry(training, np.arange(k, 0, -1, dtype=float), sketched, mx, my)
        state = gram_qr(geometry.state((start.a, start.b)))
        caches = geometry.caches(state)
        grad = geometry.gradient(state, caches)
        initial_sq = max(0.0, geometry.inner(grad, grad))
        norm_sq = initial_sq
        direction = grad
        for iteration in range(1, max_iterations + 1):
            if norm_sq <= 1e-12 * initial_sq:
                iteration -= 1
                break
            slope = geometry.inner(grad, direction)
            if slope <= 0:
                direction, slope = grad, norm_sq
            step = geometry.state(direction)
            objective = geometry.objective(state)
            for trial in range(40):
                rate = 0.5 ** trial
                candidate = gram_qr(combine(state, step, rate))
                if geometry.objective(candidate) >= objective + 1e-4 * rate * slope:
                    break
            else:
                raise FloatingPointError("RCG line search failed")
            caches = geometry.caches(candidate)
            new_grad = geometry.gradient(candidate, caches)
            projected_grad = geometry.project(candidate, caches, grad)
            projected_dir = geometry.project(candidate, caches, direction)
            delta = tuple(a - b for a, b in zip(new_grad, projected_grad))
            beta = max(0.0, geometry.inner(new_grad, delta) / norm_sq)
            direction = tuple(a + beta * b for a, b in zip(new_grad, projected_dir))
            state, grad = candidate, new_grad
            norm_sq = max(0.0, geometry.inner(grad, grad))
        ratio = np.sqrt(norm_sq / initial_sq) if initial_sq else 0.0
        status = "ok" if ratio <= 1e-6 else "iteration_cap"
        fit = Fit(*state.w, status=status)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        fit = fallback(training.p, training.q, k, "rcg_numerical_failure")
    return MethodResult(fit, sketch_rows=budget, iterations=iteration, gradient_ratio=ratio)
