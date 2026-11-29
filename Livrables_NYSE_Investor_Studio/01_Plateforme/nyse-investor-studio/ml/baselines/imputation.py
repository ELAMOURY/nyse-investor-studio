from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer


def make_mask(shape, rate: float, kind: str = "random", seed: int = 0, block_len: int = 5) -> np.ndarray:
    """True = hidden. Same (shape, rate, kind, seed) => identical mask for every model."""
    rng = np.random.default_rng(seed)
    T, N = shape
    m = np.zeros(shape, bool)
    target = int(round(rate * T * N))
    if kind == "random":
        m.flat[rng.choice(T * N, target, replace=False)] = True
    elif kind == "block":
        while m.sum() < target:
            c, t0 = rng.integers(N), rng.integers(0, max(1, T - block_len))
            m[t0:t0 + block_len, c] = True
        extra = int(m.sum() - target)
        if extra > 0:
            ones = np.argwhere(m)
            for r, c in ones[rng.permutation(len(ones))[:extra]]:
                m[r, c] = False
    else:
        raise ValueError("kind must be 'random' or 'block'")
    return m


def linear_interp(x, mask):
    df = pd.DataFrame(np.where(mask, np.nan, x))
    return df.interpolate(method="linear", limit_direction="both").to_numpy()


def knn_impute(x, mask, k: int = 5):
    """Features = all assets + scaled time index (so single-asset input works)."""
    xin = np.where(mask, np.nan, x)
    t = np.linspace(0, 1, x.shape[0])[:, None] * np.nanstd(xin)
    return KNNImputer(n_neighbors=k).fit_transform(np.hstack([xin, t]))[:, : x.shape[1]]


def calibrate_sigma(residuals_val) -> float:
    """Gaussian predictive std from VALIDATION residuals only."""
    return float(np.std(residuals_val, ddof=1))


def gaussian_samples(point, sigma: float, n: int = 100, seed: int = 0):
    return point[None] + sigma * np.random.default_rng(seed).standard_normal((n,) + point.shape)
