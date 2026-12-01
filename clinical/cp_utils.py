"""Calibration and conformal helpers shared by uncertainty.py and explain.py."""
import numpy as np
from scipy.optimize import minimize_scalar
ALPHA = 0.10
sig = lambda z: 1 / (1 + np.exp(-z))


def fit_T(z, yy):
    nll = lambda T: -np.mean(yy * np.log(sig(z / T) + 1e-9) + (1 - yy) * np.log(1 - sig(z / T) + 1e-9))
    return minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x


def conformal_q(p_cal, y_cal, alpha):
    """Mondrian (class-conditional) split-conformal thresholds on score 1 - p_y."""
    q = {}
    for c in (0, 1):
        s = np.sort(1 - (p_cal[y_cal == c] if c == 1 else 1 - p_cal[y_cal == c]))
        n = len(s)
        lev = np.ceil((n + 1) * (1 - alpha)) / n
        q[c] = 1.0 if lev > 1 else np.quantile(s, lev, method="higher")
    return q


def pred_sets(p, q):
    inc1 = (1 - p) <= q[1]
    inc0 = p <= q[0]                    # 1 - p_0 = p
    return inc0, inc1


