from fastapi.testclient import TestClient
from backend.main import app
c = TestClient(app)
POS = [{"ticker": t, "quantity": 10, "avg_price": 100} for t in ["AAPL", "MSFT", "JPM"]]


def test_health_and_models_honest():
    assert c.get("/health").json() == {"status": "ok"}
    st = {m["model"]: m for m in c.get("/models").json()}
    assert st["timegrad"]["status"] == "unavailable" and st["csdi"]["status"] == "unavailable"


def test_portfolio_analyze_flags_illustrative():
    j = c.post("/portfolio/analyze", json={"positions": POS}).json()
    assert j["data"]["illustrative"] is True and "not a live quote" in j["data"]["kind"]
    assert j["summary"]["n_positions"] == 3 and -1 <= j["risk"]["max_drawdown"] <= 0


def test_validation_errors():
    assert c.post("/portfolio/analyze", json={"positions": []}).status_code == 422
    assert c.post("/risk/stress", json={"values": {"A": 1}, "broad_shock": -5}).status_code == 422


def test_optimize_and_benchmark():
    j = c.post("/optimize", json={"tickers": ["AAPL", "MSFT", "JPM"], "current_values": {"AAPL": 500, "MSFT": 300, "JPM": 200}}).json()
    assert abs(sum(j["allocations"]["min_variance"]["weights"].values()) - 1) < 1e-6
    b = c.post("/benchmark/imputation", json={"tickers": ["AAPL", "MSFT"], "rates": [0.1, 0.5], "seeds": [0]}).json()
    assert {r["model"] for r in b["results"]} == {"linear", "linear_calibrated", "knn", "knn_calibrated"}
    assert b["csdi"]["status"] == "unavailable"
