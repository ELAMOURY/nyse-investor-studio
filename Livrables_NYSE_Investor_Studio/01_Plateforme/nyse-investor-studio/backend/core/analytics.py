"""Portfolio & risk analytics. All functions are pure (no I/O).

Conventions: prices are adjusted closes (DataFrame, index=dates, columns=tickers).
Returns are simple daily returns unless stated. Annualisation uses 252 trading days.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def simple_returns(prices):
    return prices.pct_change().dropna(how="all")


def log_returns(prices):
    return np.log(prices).diff().dropna(how="all")


def prices_from_log_returns(last_price: float, log_rets: np.ndarray) -> np.ndarray:
    """P_{t+k} = P_t * exp(sum_{i<=k} r_i). Assumes log returns of adjusted prices."""
    return last_price * np.exp(np.cumsum(log_rets, axis=-1))


def annualized_volatility(returns: pd.Series) -> float:
    return float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))


def max_drawdown(value: pd.Series) -> float:
    """Most negative peak-to-trough decline, as a fraction (e.g. -0.23)."""
    return float((value / value.cummax() - 1.0).min())


def historical_var(returns: pd.Series, alpha: float = 0.95) -> float:
    """Loss threshold (positive number) exceeded with probability (1-alpha) historically."""
    return float(-np.quantile(returns.dropna(), 1 - alpha))


def historical_cvar(returns: pd.Series, alpha: float = 0.95) -> float:
    """Mean loss (positive) in the worst (1-alpha) tail; always >= VaR."""
    r = returns.dropna()
    q = np.quantile(r, 1 - alpha)
    return float(-r[r <= q].mean())


def sharpe_ratio(returns: pd.Series, rf_annual: float = 0.0) -> float:
    ex = returns - rf_annual / TRADING_DAYS
    sd = ex.std(ddof=1)
    return float(ex.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else float("nan")


def rolling_volatility(returns: pd.Series, window: int = 21) -> pd.Series:
    return returns.rolling(window).std(ddof=1) * np.sqrt(TRADING_DAYS)


def herfindahl(weights) -> float:
    """Concentration index in [1/N, 1]."""
    w = np.asarray(weights, float)
    return float(np.sum(w**2))


def portfolio_value_series(prices: pd.DataFrame, quantities: dict) -> pd.Series:
    q = pd.Series(quantities).reindex(prices.columns).fillna(0.0)
    return (prices * q).sum(axis=1)


def position_summary(prices: pd.DataFrame, positions: list) -> dict:
    """positions: [{ticker, quantity, avg_price}] -> KPIs at the last available price."""
    last = prices.iloc[-1]
    rows, cost, mv = [], 0.0, 0.0
    for p in positions:
        px = float(last[p["ticker"]])
        v, c = px * p["quantity"], p["avg_price"] * p["quantity"]
        rows.append({**p, "last_price": px, "market_value": v, "cost": c,
                     "unrealized_pnl": v - c, "unrealized_pnl_pct": (v / c - 1) if c else None})
        cost += c; mv += v
    for r in rows:
        r["weight"] = r["market_value"] / mv if mv else 0.0
    return {"market_value": mv, "invested": cost, "unrealized_pnl": mv - cost, "positions": rows,
            "as_of": str(prices.index[-1].date()), "n_positions": len(rows)}


def stress_test(value_by_asset: dict, shocks: dict, broad_shock: float = 0.0) -> dict:
    """Instantaneous scenario; a per-asset shock overrides the broad shock. NOT a prediction."""
    before = sum(value_by_asset.values())
    after_by = {t: v * (1 + shocks.get(t, broad_shock)) for t, v in value_by_asset.items()}
    after = sum(after_by.values())
    return {"before": before, "after": after, "change": after - before,
            "change_pct": (after / before - 1) if before else 0.0, "after_by_asset": after_by}
