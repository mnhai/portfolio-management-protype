"""Comprehensive unit & Streamlit AppTest suite for myapp14.py (v2 Bloomberg Portfolio Terminal)."""
from pathlib import Path
import py_compile
import warnings
import numpy as np
import pandas as pd
import pytest
import streamlit as st
import yfinance as yf
from streamlit.testing.v1 import AppTest

APP14_PATH = Path(__file__).resolve().parent.parent / "myapp14.py"

from myapp14 import (
    FACTOR_ETFS,
    align_and_validate_prices,
    compute_risk_stats,
    compute_shrunk_mu,
    compute_unified_regime,
    optimize_portfolios,
    run_3factor_ols,
    run_monte_carlo,
    simulate_portfolio,
    simulate_regime_strategy,
)


def _synthetic_returns(n_days=300, seed=42):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=n_days)
    return pd.DataFrame(
        rng.normal(0.0008, 0.015, size=(n_days, 3)),
        index=idx,
        columns=["AAPL", "MSFT", "NVDA"],
    )


def _mock_yf_download_factory(n_days=300, invalid_symbols=None):
    """Create a deterministic offline mock for yfinance.download returning MultiIndex OHLCV."""
    invalid_symbols = set(invalid_symbols or [])

    def _mock_download(symbols, start=None, auto_adjust=True, progress=False, **kwargs):
        sym_list = [symbols] if isinstance(symbols, str) else list(symbols)
        idx = pd.bdate_range("2023-01-02", periods=n_days)
        close_dict = {}
        for i, sym in enumerate(sym_list):
            if sym in invalid_symbols:
                close_dict[sym] = np.full(n_days, np.nan)
            else:
                rng = np.random.default_rng(100 + i)
                rets = rng.normal(0.0006, 0.014, size=n_days)
                close_dict[sym] = 100.0 * np.cumprod(1.0 + rets)
        close_df = pd.DataFrame(close_dict, index=idx)
        return pd.concat({"Close": close_df}, axis=1)

    return _mock_download


# =============================================================================
# 1. STATIC & STRUCTURAL COMPATIBILITY TESTS
# =============================================================================
def test_myapp14_compiles():
    py_compile.compile("myapp14.py", doraise=True)


def test_myapp14_modern_streamlit_api_and_cleaned_tab5():
    with open("myapp14.py", "r", encoding="utf-8") as f:
        src = f.read()
    # Ensure deprecated use_container_width is not used
    assert "use_container_width=" not in src
    assert 'width="stretch"' in src
    # Ensure redundant Highest/Lowest Beta Names tables remain removed
    assert "Highest Beta Names" not in src
    assert "Lowest Beta Names" not in src


# =============================================================================
# 2. QUANT ANALYTICS ENGINE UNIT TESTS
# =============================================================================
def test_grand_mean_shrinkage():
    rets = _synthetic_returns()
    mu_hist = rets.mean() * 252
    mu_0 = compute_shrunk_mu(rets, lam=0.0)
    mu_1 = compute_shrunk_mu(rets, lam=1.0)
    mu_half = compute_shrunk_mu(rets, lam=0.5)

    np.testing.assert_allclose(mu_0.values, mu_hist.values)
    np.testing.assert_allclose(mu_1.values, np.full(3, mu_hist.mean()))
    np.testing.assert_allclose(mu_half.values, 0.5 * mu_hist.values + 0.5 * mu_hist.mean())


def test_optimizers_respect_min_max_bounds_and_safe_clamping():
    rets = _synthetic_returns()
    mu = compute_shrunk_mu(rets, lam=0.3)

    opt = optimize_portfolios(rets, mu, rf=0.04, min_w=0.10, max_w=0.50)
    for key in ("max_sharpe_w", "min_var_w"):
        w = opt[key]
        assert pytest.approx(w.sum(), 1e-4) == 1.0
        assert (w >= 0.10 - 1e-4).all()
        assert (w <= 0.50 + 1e-4).all()
    assert opt["min_var_stats"][1] <= opt["max_sharpe_stats"][1] + 1e-5

    # Infeasible user bounds (min_w > 1/3, max_w < 1/3) must clamp safely to 1/3
    opt_clamped = optimize_portfolios(rets, mu, rf=0.04, min_w=0.40, max_w=0.20)
    safe_min, safe_max = opt_clamped["bounds_used"]
    assert pytest.approx(safe_min, 1e-6) == 1.0 / 3.0
    assert pytest.approx(safe_max, 1e-6) == 1.0 / 3.0
    np.testing.assert_allclose(opt_clamped["max_sharpe_w"], np.full(3, 1.0 / 3.0), atol=1e-4)


def test_vectorized_monte_carlo():
    rets = _synthetic_returns()
    mu = compute_shrunk_mu(rets, lam=0.3)
    cov = rets.cov().values * 252
    mc = run_monte_carlo(mu.values, cov, rf=0.02, n_portfolios=1000)
    assert len(mc) == 1000
    assert (mc["Volatility"] > 0).all()


def test_rebalance_frequencies_and_transaction_costs():
    rets = _synthetic_returns(252)
    w = np.array([0.4, 0.3, 0.3])

    net_m0, gross_m0, to_m0 = simulate_portfolio(rets, w, freq="M", cost_bps=0.0)
    net_m20, gross_m20, to_m20 = simulate_portfolio(rets, w, freq="M", cost_bps=20.0)
    net_q20, gross_q20, to_q20 = simulate_portfolio(rets, w, freq="Q", cost_bps=20.0)
    net_d20, gross_d20, to_d20 = simulate_portfolio(rets, w, freq="D", cost_bps=20.0)
    net_bh, _, to_bh = simulate_portfolio(rets, w, freq="None", cost_bps=20.0)

    np.testing.assert_allclose(net_m0.values, gross_m0.values)
    assert to_bh == 0.0
    assert 0.0 < to_q20 < to_m20 < to_d20
    assert (1 + net_m20).prod() < (1 + gross_m20).prod()
    assert (1 + net_q20).prod() < (1 + gross_q20).prod()
    assert (1 + net_d20).prod() < (1 + gross_d20).prod()


def test_risk_stats_complete_keys():
    rets = _synthetic_returns(252)["AAPL"]
    stats = compute_risk_stats(rets, rf=0.02, ann_turnover=0.25)
    expected_keys = [
        "Total Return", "CAGR", "Annual Volatility", "Sharpe Ratio",
        "Sortino Ratio", "Max Drawdown", "Calmar Ratio",
        "VaR 95% (1D)", "CVaR 95% (1D)", "Annual Turnover",
    ]
    for k in expected_keys:
        assert k in stats
    assert stats["Max Drawdown"] <= 0.0
    assert stats["CVaR 95% (1D)"] <= stats["VaR 95% (1D)"] + 1e-9


def test_unified_regime_and_bear_cash_rf():
    rets = _synthetic_returns(300)
    spy_ret = pd.Series(np.random.default_rng(7).normal(0.0005, 0.01, 300), index=rets.index)
    spy_price = 400 * (1 + spy_ret).cumprod()

    reg_df = compute_unified_regime(spy_price, spy_ret, bull_th=0.66, bear_th=0.33, vol_q=0.70)
    assert set(reg_df["Regime"].unique()).issubset({"BULL", "NEUTRAL", "BEAR"})

    w = np.array([1 / 3, 1 / 3, 1 / 3])
    strat_net, strat_to = simulate_regime_strategy(rets, reg_df, bull_w=w, neutral_w=w, rf=0.04, cost_bps=10.0)
    assert len(strat_net) == len(reg_df)
    assert strat_to >= 0.0

    # Pure BEAR regime (after day-0 shift(1) NEUTRAL) with 0 bps cost must earn exact rf/252 daily
    all_bear = reg_df.copy()
    all_bear["Regime"] = "BEAR"
    bear_net, _ = simulate_regime_strategy(rets, all_bear, bull_w=w, neutral_w=w, rf=0.05, cost_bps=0.0)
    np.testing.assert_allclose(bear_net.iloc[1:].values, np.full(len(bear_net) - 1, 0.05 / 252.0))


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
    port_ret = (rf / 252) + (0.05 / 252) + 1.2 * mkt + 0.4 * size - 0.3 * mom + rng.normal(0, 0.0001, 400)

    res = run_3factor_ols(port_ret, factors, rf=rf)
    assert pytest.approx(res["betas"]["MKT"], abs=0.02) == 1.2
    assert pytest.approx(res["betas"]["SIZE"], abs=0.02) == 0.4
    assert pytest.approx(res["betas"]["MOM"], abs=0.02) == -0.3
    assert pytest.approx(res["alpha_ann"], abs=0.01) == 0.05
    assert res["r2"] > 0.99


def test_align_and_validate_prices_warnings_and_errors():
    idx = pd.bdate_range("2022-01-03", periods=200)
    df = pd.DataFrame({
        "AAPL": np.linspace(100, 150, 200),
        "NEWIPO": [np.nan] * 50 + list(np.linspace(20, 30, 150)),
        "SPY": np.linspace(400, 450, 200),
        "IWM": np.linspace(180, 200, 200),
        "MTUM": np.linspace(150, 180, 200),
    }, index=idx)

    # Late IPO triggers warning but succeeds
    aligned, warn, err = align_and_validate_prices(df, ["AAPL", "NEWIPO"])
    assert err is None
    assert warn is not None and "NEWIPO" in warn
    assert len(aligned) == 150

    # Missing ticker returns error
    aligned_m, _, err_m = align_and_validate_prices(df, ["AAPL", "MISSING"])
    assert aligned_m is None
    assert err_m is not None and "MISSING" in err_m

    # Too few common trading days (< 60) returns error
    short_df = df.iloc[:40].copy()
    short_df["NEWIPO"] = np.linspace(20, 30, 40)
    aligned_s, _, err_s = align_and_validate_prices(short_df, ["AAPL", "NEWIPO"])
    assert aligned_s is None
    assert err_s is not None and "60" in err_s


# =============================================================================
# 3. STREAMLIT APPTEST END-TO-END COMPATIBILITY TESTS (Offline Mocked)
# =============================================================================
def test_streamlit_apptest_default_and_form_submit(monkeypatch):
    st.cache_data.clear()
    monkeypatch.setattr(yf, "download", _mock_yf_download_factory(n_days=260))

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        at = AppTest.from_file(str(APP14_PATH), default_timeout=20)
        at.run()

        assert len(at.exception) == 0
        assert len(at.error) == 0
        assert len(at.metric) == 15
        assert len(at.dataframe) == 4

        # Submit form after switching rebalance frequency
        at.sidebar.selectbox[0].set_value("None (Buy & Hold)")
        at.sidebar.button[0].click().run()
        assert len(at.exception) == 0

        st_warns = [
            x for x in w
            if "streamlit" in (x.filename or "").lower() or "myapp14" in (x.filename or "").lower()
        ]
        assert len(st_warns) == 0


def test_streamlit_apptest_spy_in_portfolio_no_duplicate_error(monkeypatch):
    """Regression test: including SPY in portfolio tickers must not crash px.imshow correlation matrix."""
    st.cache_data.clear()
    monkeypatch.setattr(yf, "download", _mock_yf_download_factory(n_days=260))

    at = AppTest.from_file(str(APP14_PATH), default_timeout=20)
    at.run()
    at.sidebar.text_input[0].set_value("AAPL,SPY,MSFT").run()

    assert len(at.exception) == 0
    assert len(at.error) == 0


def test_streamlit_apptest_edge_cases_single_empty_and_invalid_tickers(monkeypatch):
    st.cache_data.clear()
    monkeypatch.setattr(yf, "download", _mock_yf_download_factory(n_days=260, invalid_symbols={"ZZZZZZ999"}))

    at = AppTest.from_file(str(APP14_PATH), default_timeout=20)
    at.run()

    # Single ticker -> graceful info banner, no crash
    at.sidebar.text_input[0].set_value("AAPL").run()
    assert len(at.exception) == 0
    assert len(at.info) == 1

    # Invalid ticker -> graceful error banner, no crash
    at.sidebar.text_input[0].set_value("AAPL,ZZZZZZ999").run()
    assert len(at.exception) == 0
    assert len(at.error) >= 1

    # Empty ticker input -> graceful error banner, no ZeroDivisionError
    at.sidebar.text_input[0].set_value("").run()
    assert len(at.exception) == 0
    assert len(at.error) >= 1
