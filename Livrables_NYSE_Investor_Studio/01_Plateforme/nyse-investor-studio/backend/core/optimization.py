"""Allocation laboratory: long-only, fully invested, historical estimates only (no brokerage)."""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize


def equal_weight(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)


def _solve(obj, n, max_weight=1.0):
    res = minimize(obj, equal_weight(n), method="SLSQP", bounds=[(0, max_weight)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   options={"maxiter": 500, "ftol": 1e-12})
    if not res.success:
        raise ValueError(f"Optimizer failed: {res.message}")
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def min_variance(cov, max_weight: float = 1.0):
    return _solve(lambda w: w @ cov @ w, cov.shape[0], max_weight)


def mean_variance(mu, cov, risk_aversion: float = 5.0, max_weight: float = 1.0):
    """maximise mu'w - (lambda/2) w' Sigma w  (annualised inputs)."""
    return _solve(lambda w: -(mu @ w) + 0.5 * risk_aversion * w @ cov @ w, len(mu), max_weight)


def portfolio_stats(w, mu, cov) -> dict:
    return {"expected_return": float(mu @ w), "volatility": float(np.sqrt(w @ cov @ w))}


def rebalance(values: dict, prices: dict, target: dict, cost_bps: float = 10.0) -> dict:
    """Simulation only. Trades in shares; cost = bps of traded notional."""
    total = sum(values.values())
    trades, traded = [], 0.0
    for t in values:
        dv = target.get(t, 0.0) * total - values[t]
        traded += abs(dv)
        trades.append({"ticker": t, "current_weight": values[t] / total, "target_weight": target.get(t, 0.0),
                       "trade_value": dv, "trade_shares": dv / prices[t],
                       "side": "BUY" if dv > 0 else "SELL" if dv < 0 else "HOLD"})
    return {"trades": trades, "turnover": traded / total / 2 if total else 0.0,
            "transaction_cost": traded * cost_bps / 1e4, "cost_bps": cost_bps}
