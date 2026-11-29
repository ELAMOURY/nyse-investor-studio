"""Construit web/data/real.json : OHLC ajusté de 41 titres NYSE (2010-2016) + noms et secteurs GICS (en français)."""
import json, pathlib, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]
T = "AAPL MSFT AMZN JPM XOM GOOG WMT KO PG JNJ PFE MRK UNH GE IBM INTC CSCO ORCL T VZ CVX BAC WFC GS DIS MCD NKE HD CAT BA PEP GILD V AMGN LMT UPS DUK NEE AXP TXN QCOM".split()
FR = {"Information Technology": "Technologie", "Financials": "Finance", "Energy": "Énergie", "Consumer Discretionary": "Conso. cyclique",
      "Consumer Staples": "Conso. de base", "Health Care": "Santé", "Industrials": "Industrie", "Telecommunications Services": "Télécoms",
      "Utilities": "Services publics", "Materials": "Matériaux", "Real Estate": "Immobilier"}
p = pd.read_csv(ROOT / "data/raw/prices-split-adjusted.csv"); p = p[p.symbol.isin(T)]
sec = pd.read_csv(ROOT / "data/raw/securities.csv").set_index("Ticker symbol")
piv = {c: p.pivot(index="date", columns="symbol", values=c)[T] for c in ["open", "high", "low", "close"]}
assert piv["close"].notna().all().all()
out = {"dates": list(piv["close"].index),
       "px": {t: {k: [round(float(x), 2) for x in piv[k][t].values] for k in ["open", "high", "low", "close"]} for t in T},
       "meta": {"names": {t: str(sec.loc[t, "Security"]).replace(" Inc.", "").replace(" Inc", "").replace(" Corp.", "").replace(" Co.", "").strip() for t in T},
                "sectors": {t: FR.get(sec.loc[t, "GICS Sector"], sec.loc[t, "GICS Sector"]) for t in T}}}
(ROOT / "web/data/real.json").write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
print(len(T), "titres,", len(out["dates"]), "séances ->", ROOT / "web/data/real.json")
