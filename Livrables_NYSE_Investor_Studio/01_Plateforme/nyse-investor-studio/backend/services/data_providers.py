"""Replaceable market-data providers. Every result carries source + retrieval timestamp."""
from __future__ import annotations
import io
from datetime import datetime, timezone
from typing import Protocol
import numpy as np
import pandas as pd

SUPPORTED = {"AAPL": "Apple", "MSFT": "Microsoft", "AMZN": "Amazon", "JPM": "JPMorgan Chase", "XOM": "Exxon Mobil"}


class PriceResult:
    def __init__(self, prices: pd.DataFrame, source: str, illustrative: bool = False):
        self.prices, self.source, self.illustrative = prices, source, illustrative
        self.retrieved_at = datetime.now(timezone.utc).isoformat()

    def meta(self) -> dict:
        return {"source": self.source, "retrieved_at": self.retrieved_at, "illustrative": self.illustrative,
                "kind": "historical_daily_adjusted_close (not a live quote)",
                "start": str(self.prices.index[0].date()), "end": str(self.prices.index[-1].date()),
                "rows": len(self.prices)}


class MarketDataProvider(Protocol):
    def get_prices(self, tickers: list[str], start: str, end: str) -> PriceResult: ...


class YahooProvider:
    def get_prices(self, tickers, start, end):
        import yfinance as yf  # lazy: optional at import time
        df = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
        if isinstance(df, pd.Series):
            df = df.to_frame(tickers[0])
        df = df.dropna(how="all")
        if df.empty:
            raise ValueError("Yahoo Finance returned no data (network blocked or invalid tickers).")
        return PriceResult(df, "Yahoo Finance via yfinance")


class CsvProvider:
    """Wide CSV: first column = date, other columns = tickers."""
    def __init__(self, content: bytes, name: str = "user_upload.csv"):
        self.content, self.name = content, name

    def get_prices(self, tickers, start, end):
        df = pd.read_csv(io.BytesIO(self.content), index_col=0, parse_dates=True).sort_index()
        validate_prices(df)
        cols = [t for t in tickers if t in df.columns] or list(df.columns)
        return PriceResult(df.loc[start:end, cols], f"User CSV: {self.name}")


class SyntheticProvider:
    """Correlated GBM. ALWAYS flagged illustrative; for tests/demo only."""
    def get_prices(self, tickers, start="2020-01-01", end="2022-12-31", seed: int = 7):
        idx = pd.bdate_range(start, end)
        n = len(tickers)
        rng = np.random.default_rng(seed)
        A = rng.normal(size=(n, n)); cov = (A @ A.T / n * 0.5 + np.eye(n) * 0.5) * (0.0002)
        r = rng.multivariate_normal(np.full(n, 0.0004), cov, size=len(idx))
        return PriceResult(pd.DataFrame(100 * np.exp(np.cumsum(r, 0)), index=idx, columns=tickers),
                           "Synthetic correlated GBM (illustrative data)", illustrative=True)


def validate_prices(df: pd.DataFrame) -> dict:
    if df.shape[0] < 30:
        raise ValueError("At least 30 rows are required.")
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError("Dates must be strictly increasing and unique.")
    if (df <= 0).any().any():
        raise ValueError("Prices must be strictly positive.")
    return {"missing_pct": float(df.isna().mean().mean()), "rows": int(df.shape[0])}
