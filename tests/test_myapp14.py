"""Unit tests for myapp14.py (v2 Bloomberg Portfolio Terminal — 6 core upgrades)."""
import py_compile
import numpy as np
import pandas as pd
import pytest

from myapp14 import (
    compute_shrunk_mu,
    optimize_portfolios,
    run_monte_carlo,
    simulate_portfolio,
    compute_risk_stats,
    compute_unified_regime,
    simulate_regime_strategy,
    run_3factor_ols,
    align_and_validate_prices,
)


def _synthetic_returns(n_days=300, seed=42):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=n_days)
    df = pd.DataFrame(
        rng.normal(0.0008, 0.015, size=(n_days, 3)),
        index=idx,
        columns=["AAPL", "MSFT", "NVDA"],
    )
    return df


def test_myapp14_compiles():
    py_compile.compile("myapp14.py", doraise=True)


def test_grand_mean_shrinkage():
    rets = _synthetic_returns()
    mu_hist = rets.mean() * 252
    mu_0 = compute_shrunk_mu(rets, lam=0.0)
    mu_1 = compute_shrunk_mu(rets, lam=1.0)
    mu_half = compute_shrunk_mu(rets, lam=0.5)

    np.testing.assert_allclose(mu_0.values, mu_hist.values)
    np.testing.assert_allclose(mu_1.values, np.full(3, mu_hist.mean()))
    np.testing.assert_allclose(mu_half.values, 0.5 * mu_hist.values + 0.5 * mu_hist.mean())


def test_optimizers_respect_min_max_bounds():
    rets = _synthetic_returns()
    mu = compute_shrunk_mu(rets, lam=0.3)
    opt = optimize_portfolios(rets, mu, rf=0.04, min_w=0.10, max_w=0.50)

    for key in ("max_sharpe_w", "min_var_w"):
        w = opt[key]
        assert pytest.approx(w.sum(), 1e-4) == 1.0
        assert (w >= 0.10 - 1e-4).all()
        assert (w <= 0.50 + 1e-4).all()

    # Min variance volatility must be <= Max Sharpe volatility
    assert opt["min_var_stats"][1] <= opt["max_sharpe_stats"][1] + 1e-5


def test_vectorized_monte_carlo():
    rets = _synthetic_returns()
    mu = compute_shrunk_mu(rets, lam=0.3)
    cov = rets.cov().values * 252
    mc = run_monte_carlo(mu.values, cov, rf=0.02, n_portfolios=1000)
    assert len(mc) == 1000
    assert (mc["Volatility"] > 0).all()


def test_rebalance_and_transaction_costs():
    rets = _synthetic_returns(252)
    w = np.array([0.4, 0.3, 0.3])

    net_0, gross_0, to_0 = simulate_portfolio(rets, w, freq="M", cost_bps=0.0)
    net_20, gross_20, to_20 = simulate_portfolio(rets, w, freq="M", cost_bps=20.0)
    net_bh, _, to_bh = simulate_portfolio(rets, w, freq="None", cost_bps=20.0)

    np.testing.assert_allclose(net_0.values, gross_0.values)
    assert to_0 > 0
    assert to_bh == 0.0
    assert (1 + net_20).prod() < (1 + gross_20).prod()


def test_risk_stats_complete_keys():
    rets = _synthetic_returns(252)["AAPL"]
    stats = compute_risk_stats(rets, rf=0.02, ann_turnover=0.25)
    for k in ["Total Return", "CAGR", "Annual Volatility", "Sharpe Ratio", "Sortino Ratio", "Max Drawdown", "Calmar Ratio", "VaR 95% (1D)", "CVaR 95% (1D)", "Annual Turnover"]:
        assert k in stats
    assert stats["Max Drawdown"] <= 0.0
    assert stats["CVaR 95% (1D)"] <= stats["VaR 95% (1D)"] + 1e-9


def test_unified_regime_and_strategy_no_crash():
    rets = _synthetic_returns(300)
    spy_ret = pd.Series(np.random.default_rng(7).normal(0.0005, 0.01, 300), index=rets.index)
    spy_price = 400 * (1 + spy_ret).cumprod()

    reg_df = compute_unified_regime(spy_price, spy_ret, bull_th=0.66, bear_th=0.33, vol_q=0.70)
    assert set(reg_df["Regime"].unique()).issubset({"BULL", "NEUTRAL", "BEAR"})

    w = np.array([1 / 3, 1 / 3, 1 / 3])
    strat_net, strat_to = simulate_regime_strategy(rets, reg_df, bull_w=w, neutral_w=w, rf=0.04, cost_bps=10.0)
    assert len(strat_net) == len(reg_df)
    assert strat_to >= 0.0


def test_3factor_ols_recovers_true_betas():
    rng = np.random.default_rng(123)
    idx = pd.bdate_range("2023-01-02", periods=400)
    factors = pd.DataFrame({
        "SPY": rng.normal(0.0005, 0.01, 400),
        "IWM": rng.normal(0.0004, 0.012, 400),
        "MTUM": rng.normal(0.0006, 0.011, 400),
    }, index=idx)

    rf = 0.02
    mkt = factors["SPY"] - rf / 252
    size = factors["IWM"] - factors["SPY"]
    mom = factors["MTUM"] - factors["SPY"]
    # True alpha_ann = 0.05, betas = (1.2, 0.4, -0.3)
    port_ret = (rf / 252) + (0.05 / 252) + 1.2 * mkt + 0.4 * size - 0.3 * mom + rng.normal(0, 0.0001, 400)

    res = run_3factor_ols(port_ret, factors, rf=rf)
    assert pytest.approx(res["betas"]["MKT"], abs=0.02) == 1.2
    assert pytest.approx(res["betas"]["SIZE"], abs=0.02) == 0.4
    assert pytest.approx(res["betas"]["MOM"], abs=0.02) == -0.3
    assert pytest.approx(res["alpha_ann"], abs=0.01) == 0.05
    assert res["r2"] > 0.99


def test_align_warns_on_late_ipo():
    idx = pd.bdate_range("2022-01-03", periods=200)
    df = pd.DataFrame({
        "AAPL": np.linspace(100, 150, 200),
        "NEWIPO": [np.nan] * 50 + list(np.linspace(20, 30, 150)),
        "SPY": np.linspace(400, 450, 200),
        "IWM": np.linspace(180, 200, 200),
        "MTUM": np.linspace(150, 180, 200),
    }, index=idx)
    aligned, warn, err = align_and_validate_prices(df, ["AAPL", "NEWIPO"])
    assert err is None
    assert warn is not None and "NEWIPO" in warn
    assert len(aligned) == 150
