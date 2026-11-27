"""Shared SRHT and CountSketch transforms for paired data."""
import numpy as np

from .cca import gram_moments, solve
from .sampling import MethodResult


def hadamard_inplace(values):
    n, width = values.shape
    span = 1
    while span < n:
        pairs = values.reshape(-1, 2, span, width)
        left, right = pairs[:, 0], pairs[:, 1]
        previous = left.copy()
        np.add(previous, right, out=left)
        np.subtract(previous, right, out=right)
        span *= 2
    values /= np.sqrt(n)


def means(training):
    mx, my = np.zeros(training.p), np.zeros(training.q)
    for _, x, y in training.blocks("centering"):
        mx += x.sum(axis=0)
        my += y.sum(axis=0)
    return mx / training.n, my / training.n


def srht(training, k, budget, rng):
    n2 = 1 << (training.n - 1).bit_length()
    mx, my = means(training)
    signs = 2 * rng.integers(0, 2, size=training.n) - 1
    values = np.zeros((n2, training.p + training.q))
    for batch, x, y in training.blocks("srht_input"):
        signs_block = signs[batch, None]
        values[batch, :training.p] = (x - mx) * signs_block
        values[batch, training.p:] = (y - my) * signs_block
    hadamard_inplace(values)
    selected = rng.choice(n2, size=budget, replace=False)
    sketch = values[selected] * np.sqrt(n2 / budget)
    fit = solve(gram_moments(sketch[:, :training.p], sketch[:, training.p:], training.n), k)
    return MethodResult(fit=fit, sketch_rows=budget)


def count_sketch(training, budget, rng, mx, my):
    x_sketch = np.zeros((budget, training.p))
    y_sketch = np.zeros((budget, training.q))
    bucket = rng.integers(budget, size=training.n)
    signs = 2 * rng.integers(0, 2, size=training.n) - 1
    for batch, x, y in training.blocks("countsketch"):
        np.add.at(x_sketch, bucket[batch], (x - mx) * signs[batch, None])
        np.add.at(y_sketch, bucket[batch], (y - my) * signs[batch, None])
    return x_sketch, y_sketch
