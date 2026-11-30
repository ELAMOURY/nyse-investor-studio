"""CRPS / nCRPS for sample-based predictive distributions.

CRPS(F, y) = E|X - y| - 0.5 E|X - X'|,  X, X' ~ F iid (estimated from samples).
A deterministic forecast is a Dirac distribution => CRPS = |x - y|.

nCRPS = mean_masked(CRPS) / s,  s = mean(|x|) over the TRAINING split only (same s for all models).
"""
from __future__ import annotations
import numpy as np


def crps_samples(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """samples: (S, ...), y: (...) -> CRPS per element."""
    s = np.sort(samples, axis=0)
    S = s.shape[0]
    term1 = np.abs(s - y[None]).mean(axis=0)
    i = np.arange(1, S + 1).reshape((S,) + (1,) * y.ndim)
    e_xx = (2.0 / S**2) * ((2 * i - S - 1) * s).sum(axis=0)   # E|X-X'|
    return term1 - 0.5 * e_xx


def crps_deterministic(pred, y):
    return np.abs(pred - y)


def train_scale(train_values: np.ndarray) -> float:
    s = float(np.nanmean(np.abs(train_values)))
    if s == 0:
        raise ValueError("Degenerate training scale")
    return s


def ncrps(crps_vals, scale: float) -> float:
    return float(np.mean(crps_vals) / scale)
