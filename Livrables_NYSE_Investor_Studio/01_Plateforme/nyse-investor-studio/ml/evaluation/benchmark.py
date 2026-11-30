"""Benchmark harness: identical masks/targets for every model. CSDI plugs in via `extra_models`."""
from __future__ import annotations
import numpy as np
from ml.baselines.imputation import make_mask, linear_interp, knn_impute, calibrate_sigma, gaussian_samples
from .crps import crps_deterministic, crps_samples, ncrps, train_scale


def run_benchmark(data, rates=(0.1, 0.2, 0.3, 0.5), seeds=(0, 1, 2), kind="random",
                  train_frac=0.6, val_frac=0.2, extra_models=None) -> list:
    """data: (T, N). Chronological split; scale from train; sigma calibrated on val; scored on test."""
    T = data.shape[0]
    i_tr, i_va = int(T * train_frac), int(T * (train_frac + val_frac))
    train, val, test = data[:i_tr], data[i_tr:i_va], data[i_va:]
    scale, out = train_scale(train), []
    for rate in rates:
        for seed in seeds:
            mv = make_mask(val.shape, rate, kind, seed + 10_000)
            sig = {"linear": calibrate_sigma((linear_interp(val, mv) - val)[mv]),
                   "knn": calibrate_sigma((knn_impute(val, mv) - val)[mv])}
            mt = make_mask(test.shape, rate, kind, seed)       # SAME mask for all models
            y = test[mt]
            base = {"rate": rate, "seed": seed, "kind": kind, "scale": scale,
                    "n_masked": int(mt.sum()), "source": "executed_now"}
            for name, p in (("linear", linear_interp(test, mt)), ("knn", knn_impute(test, mt))):
                for variant, c in ((name, crps_deterministic(p[mt], y)),
                                   (name + "_calibrated", crps_samples(gaussian_samples(p[mt], sig[name], 100, seed), y))):
                    out.append({**base, "model": variant, "crps": float(c.mean()), "ncrps": ncrps(c, scale)})
            for name, fn in (extra_models or {}).items():      # fn(test, mask) -> (S, n_masked)
                c = crps_samples(fn(test, mt), y)
                out.append({**base, "model": name, "crps": float(c.mean()), "ncrps": ncrps(c, scale)})
    return out
