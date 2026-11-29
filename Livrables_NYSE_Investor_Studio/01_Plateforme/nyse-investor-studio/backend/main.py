from __future__ import annotations
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from backend.core import analytics as A, optimization as O
from backend.services.data_providers import SUPPORTED, SyntheticProvider, YahooProvider
from backend.services.model_registry import all_status, status
from ml.evaluation.benchmark import run_benchmark

app = FastAPI(title="NYSE Investor Studio API", version="0.1.0")


def get_prices(tickers, start, end, provider):
    bad = [t for t in tickers if t not in SUPPORTED]
    if bad and provider == "yahoo":
        pass  # architecture allows extra tickers
    try:
        res = (YahooProvider() if provider == "yahoo" else SyntheticProvider()).get_prices(tickers, start, end)
    except Exception as e:
        raise HTTPException(502, f"Market data unavailable: {e}")
    return res


class Position(BaseModel):
    ticker: str
    quantity: float = Field(gt=0)
    avg_price: float = Field(gt=0)


class PortfolioReq(BaseModel):
    positions: list[Position] = Field(min_length=1)
    start: str = "2020-01-01"
    end: str = "2022-12-31"
    provider: str = "synthetic"
    rf_annual: float = 0.02
    alpha: float = Field(0.95, gt=0.5, lt=1)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/models")
def models():
    return all_status()


@app.post("/portfolio/analyze")
def analyze(req: PortfolioReq):
    tickers = [p.ticker for p in req.positions]
    res = get_prices(tickers, req.start, req.end, req.provider)
    px = res.prices
    qty = {p.ticker: p.quantity for p in req.positions}
    val = A.portfolio_value_series(px, qty)
    r = val.pct_change().dropna()
    return {"data": res.meta(),
            "summary": A.position_summary(px, [p.model_dump() for p in req.positions]),
            "risk": {"annualized_volatility": A.annualized_volatility(r), "max_drawdown": A.max_drawdown(val),
                     f"var_{req.alpha}": A.historical_var(r, req.alpha), f"cvar_{req.alpha}": A.historical_cvar(r, req.alpha),
                     "sharpe": A.sharpe_ratio(r, req.rf_annual), "herfindahl": A.herfindahl([v for v in
                        (px.iloc[-1] * pd_series(qty, px)).values / (px.iloc[-1] * pd_series(qty, px)).sum()])},
            "correlation": A.simple_returns(px).corr().round(4).to_dict()}


def pd_series(qty, px):
    import pandas as pd
    return pd.Series(qty).reindex(px.columns).fillna(0.0)


class StressReq(BaseModel):
    values: dict[str, float]
    broad_shock: float = Field(0.0, ge=-1, le=1)
    shocks: dict[str, float] = {}


@app.post("/risk/stress")
def stress(req: StressReq):
    out = A.stress_test(req.values, req.shocks, req.broad_shock)
    out["disclaimer"] = "Hypothetical scenario, not a prediction."
    return out


class OptReq(BaseModel):
    tickers: list[str] = Field(min_length=2)
    start: str = "2020-01-01"
    end: str = "2022-12-31"
    provider: str = "synthetic"
    risk_aversion: float = 5.0
    max_weight: float = Field(1.0, gt=0, le=1)
    cost_bps: float = 10.0
    current_values: dict[str, float] | None = None


@app.post("/optimize")
def optimize(req: OptReq):
    res = get_prices(req.tickers, req.start, req.end, req.provider)
    r = A.simple_returns(res.prices)
    mu, cov = r.mean().values * A.TRADING_DAYS, r.cov().values * A.TRADING_DAYS
    n = len(req.tickers)
    if req.max_weight * n < 1:
        raise HTTPException(422, "max_weight too small: weights cannot sum to 1.")
    ws = {"equal_weight": O.equal_weight(n), "min_variance": O.min_variance(cov, req.max_weight),
          "mean_variance": O.mean_variance(mu, cov, req.risk_aversion, req.max_weight)}
    out = {"data": res.meta(), "assumption": "Historical mean/covariance; not a forecast.",
           "allocations": {k: {"weights": dict(zip(req.tickers, w.round(6))), **O.portfolio_stats(w, mu, cov)} for k, w in ws.items()}}
    if req.current_values:
        out["rebalance_to_min_variance"] = O.rebalance(req.current_values, res.prices.iloc[-1].to_dict(),
                                                       dict(zip(req.tickers, ws["min_variance"])), req.cost_bps)
    return out


class BenchReq(BaseModel):
    tickers: list[str] = Field(min_length=1)
    start: str = "2020-01-01"
    end: str = "2022-12-31"
    provider: str = "synthetic"
    rates: list[float] = [0.1, 0.2, 0.3, 0.5]
    seeds: list[int] = [0, 1, 2]
    kind: str = "random"


@app.post("/benchmark/imputation")
def benchmark(req: BenchReq):
    res = get_prices(req.tickers, req.start, req.end, req.provider)
    data = A.log_returns(res.prices).dropna().values
    rows = run_benchmark(data, tuple(req.rates), tuple(req.seeds), req.kind)
    csdi = status("csdi")
    return {"data": res.meta(), "target": "daily log returns", "results": rows,
            "csdi": csdi if not csdi["inference_enabled"] else "enabled",
            "note": "All rows executed now with identical masks; CSDI excluded until weights exist."}
