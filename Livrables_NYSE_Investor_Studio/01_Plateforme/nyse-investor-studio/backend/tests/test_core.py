import numpy as np, pandas as pd, pytest
from backend.core import analytics as A, optimization as O
from ml.evaluation.crps import crps_samples, crps_deterministic, ncrps
from ml.baselines.imputation import make_mask, linear_interp


def test_max_drawdown():
    v = pd.Series([100, 120, 90, 110.0])
    assert A.max_drawdown(v) == pytest.approx(-0.25)


def test_var_cvar_ordering():
    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, 5000))
    assert A.historical_cvar(r, .95) >= A.historical_var(r, .95) > 0
    assert A.historical_var(r, .95) == pytest.approx(1.645 * 0.01, rel=0.1)


def test_log_return_roundtrip():
    p = pd.Series([100, 102, 99.0, 105])
    lr = A.log_returns(p).values
    assert A.prices_from_log_returns(100, lr)[-1] == pytest.approx(105)


def test_stress_broad_and_override():
    out = A.stress_test({"A": 100, "B": 100}, {"B": -0.5}, broad_shock=-0.1)
    assert out["after_by_asset"] == {"A": 90.0, "B": 50.0} and out["change"] == pytest.approx(-60)


def test_crps_gaussian_closed_form():
    from scipy.stats import norm
    s = np.random.default_rng(1).normal(size=(20000, 1)); y = np.array([0.7])
    exact = 0.7 * (2 * norm.cdf(0.7) - 1) + 2 * norm.pdf(0.7) - 1 / np.sqrt(np.pi)
    assert crps_samples(s, y)[0] == pytest.approx(exact, abs=0.01)


def test_crps_deterministic_is_mae():
    assert crps_deterministic(np.array([1.0]), np.array([3.0]))[0] == 2.0
    assert crps_samples(np.full((50, 1), 1.0), np.array([3.0]))[0] == pytest.approx(2.0)


def test_masks_identical_and_rate():
    m1, m2 = make_mask((200, 3), .3, "block", 5), make_mask((200, 3), .3, "block", 5)
    assert (m1 == m2).all() and m1.sum() == round(.3 * 600)


def test_linear_interp_exact_on_line():
    x = np.arange(20.0)[:, None]; m = np.zeros_like(x, bool); m[5:8] = True
    assert np.allclose(linear_interp(x, m), x)


def test_optimizers_valid_weights():
    rng = np.random.default_rng(0); B = rng.normal(size=(4, 4)); cov = B @ B.T + np.eye(4)
    w = O.min_variance(cov)
    assert w.sum() == pytest.approx(1) and (w >= -1e-9).all()
    assert w @ cov @ w <= O.equal_weight(4) @ cov @ O.equal_weight(4) + 1e-9
    assert O.mean_variance(np.array([.1, .05, .08, .02]), cov, 3).sum() == pytest.approx(1)


def test_rebalance_costs():
    r = O.rebalance({"A": 600, "B": 400}, {"A": 10, "B": 20}, {"A": .5, "B": .5}, 10)
    assert r["transaction_cost"] == pytest.approx(0.2) and r["turnover"] == pytest.approx(0.1)
