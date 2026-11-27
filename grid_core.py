"""Common geometry and calibrated inclusion probabilities for bivariate CCA samples."""
import numpy as np
from cca_real.cca import marginal
from cca_real.sampling import calibrate
from cca_real.training import Training

class SimulatedTraining(Training):
    def __init__(self, x, y):
        self.x, self.y = x, y
        self.n, self.p = x.shape
        self.q = y.shape[1]
        self.block = 8192
        self.scans = {}


def population_view(size, decay, offset):
    index = np.arange(size)
    basis = np.cos(np.pi * (index[:, None] + 0.5) * index / size)
    basis[:, 0] /= np.sqrt(size)
    basis[:, 1:] *= np.sqrt(2 / size)
    root, _, _ = marginal(decay ** np.abs(index[:, None] - index))
    mean = 0.2 * (-1.0) ** (index + offset + 1)
    return root, basis, mean


def bounded(s, n, m):
    if s is None:
        return np.full(n, m/n)
    # Piecewise-linear root for sum_i clip(c*s_i, floor, 1) = m.
    floor = .05*m/n
    c = m/s.sum()
    for _ in range(16):
        raw = c*s
        v = np.clip(raw, floor, 1.)
        delta = m-v.sum()
        if abs(delta) <= 1e-12*m:
            return v
        active = (raw>floor)&(raw<1.)
        slope = np.sum(s, where=active)
        if slope <= 0 or c+delta/slope <= 0:
            break
        c += delta/slope
    return calibrate(s,n,m)



def check_checkpoints(folder):
    """Require checkpoints to identify the same estimator before resuming a run."""
    import csv
    from cca_real.sampling import PILOT_RULE
    for path in folder.glob("*.csv"):
        with path.open(newline="") as stream:
            first = next(csv.DictReader(stream), None)
        if first is None or first.get("pilot_rule") != PILOT_RULE:
            raise ValueError(f"{path} belongs to another fit rule. Choose a new output directory.")
