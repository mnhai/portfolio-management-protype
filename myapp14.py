"""myapp14.py — Bloomberg-Style Portfolio Terminal v2 (Lean Quant Upgrade)
Kế thừa toàn bộ tính năng 5 Tab của myapp13.py và khắc phục 6 yếu điểm cốt lõi:
1. Grand-Mean Shrinkage cho lợi suất kỳ vọng: mu = (1 - lam) * mu_hist + lam * mu_hist.mean()
2. Chặn trọng số (min/max) + Min Variance + Monte Carlo vector hóa (3 dòng) + sửa fig_opt
3. Thống nhất 1 hệ thống Regime duy nhất (rule-based có shift(1), rolling quantile, ngưỡng slider)
4. Tái cân bằng theo tần suất (None/M/Q/D) + khấu trừ turnover * cost_bps + BEAR hưởng Rf
5. Hồi quy đa biến 3 nhân tố (MKT, SIZE, MOM) + t-stat + p-value + R² (thuần NumPy)
6. 1 lần tải yfinance duy nhất + @st.cache_data + st.form (giảm lag) + UX gọn đẹp (width="stretch")
"""
from datetime import date, datetime
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.express as px
import plotly.graph_objects as go
from scipy.optimize import minimize
from scipy.stats import t as student_t


# =============================================================================
# 1. DATA ENGINE (1x yf.download + Cache + Common Alignment + Warnings)
# =============================================================================
FACTOR_ETFS = ["SPY", "IWM", "MTUM"]


@st.cache_data(ttl=3600, show_spinner=False)
def download_all_prices(tickers: tuple, start_str: str) -> pd.DataFrame:
    symbols = list(dict.fromkeys(list(tickers) + FACTOR_ETFS))
    raw = yf.download(symbols, start=start_str, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        return pd.DataFrame()
    prices = raw["Close"].copy() if "Close" in raw else raw.copy()
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=symbols[0])
    if isinstance(prices.columns, pd.MultiIndex):
        prices.columns = prices.columns.get_level_values(-1)
    prices = prices.dropna(how="all")
    return prices


def align_and_validate_prices(prices: pd.DataFrame, ticker_list: list):
    """Align all required columns to common dates and detect truncation warnings."""
    missing = [t for t in ticker_list + FACTOR_ETFS if t not in prices.columns or prices[t].dropna().empty]
    if missing:
        return None, None, f"Không tải được dữ liệu cho các mã: {', '.join(missing)}"

    sub = prices[list(dict.fromkeys(ticker_list + FACTOR_ETFS))].copy()
    first_valid = {col: sub[col].first_valid_index() for col in sub.columns}
    earliest = min(first_valid.values())
    latest_start = max(first_valid.values())
    limiting_tickers = [c for c, d in first_valid.items() if d == latest_start]

    warning_msg = None
    if (latest_start - earliest).days > 14:
        warning_msg = (
            f"Khoảng dữ liệu chung bị rút ngắn bắt đầu từ **{latest_start.strftime('%Y-%m-%d')}** "
            f"do mã giới hạn: **{', '.join(limiting_tickers)}**."
        )

    aligned = sub.dropna(how="any")
    if len(aligned) < 60:
        return None, warning_msg, f"Dữ liệu chung chỉ có {len(aligned)} phiên (< 60 phiên), không đủ để phân tích."

    return aligned, warning_msg, None


# =============================================================================
# 2. QUANT ANALYTICS ENGINE (Pure functions — fast, vectorized, testable)
# =============================================================================
def compute_shrunk_mu(returns: pd.DataFrame, lam: float = 0.3) -> pd.Series:
    """Grand-Mean Shrinkage: mu = (1 - lam) * mu_hist + lam * mu_hist.mean()"""
    mu_hist = returns.mean() * 252
    return (1.0 - lam) * mu_hist + lam * mu_hist.mean()


def optimize_portfolios(returns: pd.DataFrame, mu: pd.Series, rf: float, min_w: float, max_w: float):
    """Compute Max Sharpe & Min Variance with safe min/max bounds."""
    n = returns.shape[1]
    cov = returns.cov().values * 252
    mu_vec = mu.values

    # Ensure feasible bounds: min_w <= 1/n <= max_w
    safe_min = min(min_w, 1.0 / n)
    safe_max = max(max_w, 1.0 / n)
    bounds = tuple((safe_min, safe_max) for _ in range(n))
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
    w0 = np.ones(n) / n

    def perf(w):
        ret = float(w @ mu_vec)
        vol = float(np.sqrt(w.T @ cov @ w))
        sharpe = (ret - rf) / vol if vol > 0 else 0.0
        return ret, vol, sharpe

    res_sharpe = minimize(lambda w: -perf(w)[2], w0, method="SLSQP", bounds=bounds, constraints=constraints)
    w_sharpe = res_sharpe.x if res_sharpe.success else w0
    w_sharpe = np.clip(w_sharpe, 0, 1)
    w_sharpe /= w_sharpe.sum()

    res_minv = minimize(lambda w: perf(w)[1], w0, method="SLSQP", bounds=bounds, constraints=constraints)
    w_minv = res_minv.x if res_minv.success else w0
    w_minv = np.clip(w_minv, 0, 1)
    w_minv /= w_minv.sum()

    return {
        "max_sharpe_w": w_sharpe,
        "max_sharpe_stats": perf(w_sharpe),
        "min_var_w": w_minv,
        "min_var_stats": perf(w_minv),
        "cov": cov,
        "bounds_used": (safe_min, safe_max),
    }


def run_monte_carlo(mu_vec: np.ndarray, cov: np.ndarray, rf: float, n_portfolios: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Vectorized 3-line Monte Carlo simulation."""
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.ones(len(mu_vec)), size=n_portfolios)
    mc_ret = W @ mu_vec
    mc_vol = np.sqrt(np.einsum("ij,jk,ik->i", W, cov, W))
    mc_sharpe = np.where(mc_vol > 0, (mc_ret - rf) / mc_vol, 0.0)
    return pd.DataFrame({"Return": mc_ret, "Volatility": mc_vol, "Sharpe": mc_sharpe})


def simulate_portfolio(returns: pd.DataFrame, target_w: np.ndarray, freq: str = "M", cost_bps: float = 10.0):
    """Simulate portfolio with weight drift, periodic rebalancing, and transaction costs (turnover * cost_bps)."""
    cost_rate = cost_bps / 10000.0
    vals = returns.values
    idx = returns.index
    n_days = len(vals)

    if freq == "D":
        gross = vals @ target_w
        # Daily rebalance back to target_w after each day's drift
        cur = target_w.copy()
        turnovers = np.zeros(n_days)
        for i in range(n_days):
            r = gross[i]
            drifted = cur * (1.0 + vals[i]) / (1.0 + r) if (1.0 + r) != 0 else cur
            if i < n_days - 1:
                turnovers[i + 1] = 0.5 * np.sum(np.abs(target_w - drifted))
        net = gross - turnovers * cost_rate
        ann_turnover = float(turnovers.mean() * 252)
        return pd.Series(net, index=idx), pd.Series(gross, index=idx), ann_turnover

    periods = idx.to_period(freq) if freq in ("M", "Q") else None
    cur = target_w.copy()
    gross_out = np.zeros(n_days)
    net_out = np.zeros(n_days)
    turnovers = np.zeros(n_days)

    for i, row in enumerate(vals):
        to = 0.0
        if periods is not None and i > 0 and periods[i] != periods[i - 1]:
            to = 0.5 * np.sum(np.abs(target_w - cur))
            cur = target_w.copy()
        r = float(cur @ row)
        gross_out[i] = r
        net_out[i] = r - to * cost_rate
        turnovers[i] = to
        denom = 1.0 + r
        if denom > 0:
            cur = cur * (1.0 + row) / denom

    ann_turnover = float(turnovers.mean() * 252)
    return pd.Series(net_out, index=idx), pd.Series(gross_out, index=idx), ann_turnover


def compute_risk_stats(r: pd.Series, rf: float = 0.0, ann_turnover: float = None) -> dict:
    """Comprehensive portfolio performance & risk metrics."""
    cum = (1.0 + r).cumprod()
    dd = cum / cum.cummax() - 1.0
    years = max(len(r) / 252.0, 1e-6)
    cagr = float(cum.iloc[-1] ** (1.0 / years) - 1.0)
    vol = float(r.std() * np.sqrt(252))
    ann_ret = float(r.mean() * 252)
    sharpe = (ann_ret - rf) / vol if vol > 0 else 0.0

    neg = r[r < 0]
    downside = float(neg.std() * np.sqrt(252)) if len(neg) > 1 else 0.0
    sortino = (ann_ret - rf) / downside if downside > 0 else 0.0

    max_dd = float(dd.min())
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0
    var95 = float(r.quantile(0.05))
    cvar95 = float(r[r <= var95].mean()) if (r <= var95).any() else var95

    out = {
        "Total Return": float(cum.iloc[-1] - 1.0),
        "CAGR": cagr,
        "Annual Volatility": vol,
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": sortino,
        "Max Drawdown": max_dd,
        "Calmar Ratio": calmar,
        "VaR 95% (1D)": var95,
        "CVaR 95% (1D)": cvar95,
    }
    if ann_turnover is not None:
        out["Annual Turnover"] = ann_turnover
    return out


def compute_unified_regime(
    spy_price: pd.Series,
    spy_returns: pd.Series,
    bull_th: float = 0.66,
    bear_th: float = 0.33,
    vol_q: float = 0.70,
) -> pd.DataFrame:
    """Single unified rule-based Regime Engine (no look-ahead: rolling quantile, aligned by Date)."""
    ma_long_win = 200 if len(spy_price) >= 210 else 50
    ma50 = spy_price.rolling(50, min_periods=20).mean()
    ma_long = spy_price.rolling(ma_long_win, min_periods=20).mean()
    trend_sig = (ma50 > ma_long).astype(float) if ma_long_win == 200 else (spy_price > ma50).astype(float)

    mom_sig = (spy_price.pct_change(12) > 0).astype(float)

    vol20 = spy_returns.rolling(20).std() * np.sqrt(252)
    # Expanding/rolling quantile prevents look-ahead bias
    vol_thresh = vol20.rolling(252, min_periods=20).quantile(vol_q)
    vol_sig = (vol20 < vol_thresh).astype(float)

    df = pd.concat([spy_price, trend_sig, mom_sig, vol_sig], axis=1).dropna()
    df.columns = ["SPY", "Trend", "Momentum", "CalmVol"]
    df["Regime_Score"] = df[["Trend", "Momentum", "CalmVol"]].mean(axis=1)
    df["Regime"] = np.where(
        df["Regime_Score"] > bull_th,
        "BULL",
        np.where(df["Regime_Score"] < bear_th, "BEAR", "NEUTRAL"),
    )
    return df


def simulate_regime_strategy(
    asset_returns: pd.DataFrame,
    regime_df: pd.DataFrame,
    bull_w: np.ndarray,
    neutral_w: np.ndarray,
    rf: float = 0.02,
    cost_bps: float = 10.0,
):
    """Backtest regime switching with shift(1) (no look-ahead), BEAR -> cash @ Rf, and turnover cost."""
    common_idx = asset_returns.index.intersection(regime_df.index)
    rets = asset_returns.loc[common_idx]
    # shift(1): yesterday's regime decides today's allocation
    lagged_regime = regime_df.loc[common_idx, "Regime"].shift(1).fillna("NEUTRAL")

    cost_rate = cost_bps / 10000.0
    rf_daily = rf / 252.0
    n_assets = rets.shape[1]
    bear_w = np.zeros(n_assets)

    cur_w = neutral_w.copy()
    net_list = []
    turnovers = []

    for i, dt in enumerate(common_idx):
        state = lagged_regime.iloc[i]
        target = bull_w if state == "BULL" else (bear_w if state == "BEAR" else neutral_w)
        to = 0.5 * np.sum(np.abs(target - cur_w))
        row = rets.iloc[i].values

        if state == "BEAR":
            r_gross = rf_daily
            cur_w = bear_w.copy()
        else:
            r_gross = float(target @ row)
            denom = 1.0 + r_gross
            cur_w = target * (1.0 + row) / denom if denom > 0 else target.copy()

        net_list.append(r_gross - to * cost_rate)
        turnovers.append(to)

    strat_net = pd.Series(net_list, index=common_idx)
    ann_to = float(np.mean(turnovers) * 252)
    return strat_net, ann_to


def run_3factor_ols(port_returns: pd.Series, factor_returns: pd.DataFrame, rf: float = 0.02) -> dict:
    """Multivariate 3-Factor OLS Regression (MKT, SIZE, MOM) with t-stats, p-values, and R²."""
    F = pd.DataFrame({
        "MKT": factor_returns["SPY"] - rf / 252.0,
        "SIZE": factor_returns["IWM"] - factor_returns["SPY"],
        "MOM": factor_returns["MTUM"] - factor_returns["SPY"],
    }).dropna()

    y = (port_returns - rf / 252.0).reindex(F.index).dropna()
    F = F.loc[y.index]

    n, k = len(y), F.shape[1]
    X = np.column_stack([np.ones(n), F.values])
    coef, *_ = np.linalg.lstsq(X, y.values, rcond=None)
    resid = y.values - X @ coef
    dof = max(n - (k + 1), 1)
    s2 = float((resid @ resid) / dof)
    cov_beta = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov_beta), 1e-18))
    t_stats = coef / se
    p_vals = 2.0 * (1.0 - student_t.cdf(np.abs(t_stats), df=dof))

    ss_tot = float(np.sum((y.values - y.values.mean()) ** 2))
    r2 = 1.0 - float((resid @ resid) / ss_tot) if ss_tot > 0 else 0.0
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / dof

    table = pd.DataFrame({
        "Factor": ["Alpha (Ann.)", "MKT (SPY-Rf)", "SIZE (IWM-SPY)", "MOM (MTUM-SPY)"],
        "Estimate": [coef[0] * 252, coef[1], coef[2], coef[3]],
        "t-stat": t_stats,
        "p-value": p_vals,
        "Significant": ["Yes (95%)" if abs(t) >= 1.96 else "No" for t in t_stats],
    })

    return {
        "table": table,
        "alpha_ann": float(coef[0] * 252),
        "betas": {"MKT": float(coef[1]), "SIZE": float(coef[2]), "MOM": float(coef[3])},
        "t_stats": {"Alpha": float(t_stats[0]), "MKT": float(t_stats[1]), "SIZE": float(t_stats[2]), "MOM": float(t_stats[3])},
        "r2": r2,
        "adj_r2": adj_r2,
        "factor_df": F,
    }


def format_stats_table(df: pd.DataFrame):
    """Format percentages vs ratios cleanly row-by-row."""
    ratio_rows = {"Sharpe Ratio", "Sortino Ratio", "Calmar Ratio"}
    formatted = df.copy().astype(object)
    for idx in df.index:
        for col in df.columns:
            val = df.loc[idx, col]
            if pd.isna(val):
                formatted.loc[idx, col] = "—"
            elif idx in ratio_rows:
                formatted.loc[idx, col] = f"{val:.2f}"
            else:
                formatted.loc[idx, col] = f"{val * 100:.2f}%"
    return formatted


# =============================================================================
# 3. STREAMLIT BLOOMBERG TERMINAL UI (Clean, Fast, 5 Tabs)
# =============================================================================
def main():
    st.set_page_config(page_title="Bloomberg Portfolio Terminal v2", page_icon="📈", layout="wide")

    st.title("📈 Bloomberg-Style Portfolio Terminal (v2)")
    st.caption(
        "⚠️ *Disclaimer: Công cụ chỉ phục vụ mục đích nghiên cứu & giáo dục. "
        "Kết quả tối ưu hóa và backtest mang tính lịch sử (in-sample) và không phải khuyến nghị đầu tư.*"
    )

    # --- SIDEBAR WRAPPED IN st.form (Zero lag while dragging sliders) ---
    with st.sidebar:
        st.header("⚙️ Portfolio Builder")
        tickers_raw = st.text_input("Tickers (comma-separated)", "AAPL,MSFT,NVDA")
        ticker_list = list(dict.fromkeys([t.strip().upper() for t in tickers_raw.split(",") if t.strip()]))

        if not ticker_list:
            st.error("Vui lòng nhập ít nhất 1 mã cổ phiếu hợp lệ.")
            st.stop()

        with st.form("portfolio_config_form"):
            start_date = st.date_input("Start Date", date(2023, 1, 1))
            rf_pct = st.number_input("Risk-Free Rate (%)", min_value=0.0, max_value=15.0, value=4.0, step=0.25)
            rf = rf_pct / 100.0

            st.subheader("⚖️ Asset Weights")
            raw_w = [st.slider(t, 0.0, 1.0, round(1.0 / len(ticker_list), 2), 0.05) for t in ticker_list]

            st.subheader("🔄 Rebalance & Cost")
            rebal_label = st.selectbox("Rebalance Frequency", ["Monthly (M)", "Quarterly (Q)", "None (Buy & Hold)", "Daily (D)"])
            rebal_map = {"Monthly (M)": "M", "Quarterly (Q)": "Q", "None (Buy & Hold)": "None", "Daily (D)": "D"}
            rebal_freq = rebal_map[rebal_label]
            cost_bps = st.slider("Transaction Cost + Slippage (bps)", 0, 50, 10, 5)

            with st.expander("🎛️ Optimizer & Regime Controls"):
                shrink_lam = st.slider("Return Shrinkage (λ)", 0.0, 1.0, 0.30, 0.05, help="Kéo trung bình lịch sử về trung bình chung để giảm nhiễu")
                min_w = st.slider("Min Weight per Asset", 0.0, 0.30, 0.00, 0.05)
                max_w = st.slider("Max Weight per Asset", 0.20, 1.00, 0.50, 0.05)
                bull_th = st.slider("Regime BULL Threshold", 0.50, 0.90, 0.66, 0.05)
                bear_th = st.slider("Regime BEAR Threshold", 0.10, 0.50, 0.33, 0.05)
                vol_q = st.slider("Regime Vol Quantile", 0.50, 0.90, 0.70, 0.05)

            submitted = st.form_submit_button("🚀 Apply Settings", width="stretch")

    weights = np.array(raw_w, dtype=float)
    weights = np.ones(len(ticker_list)) / len(ticker_list) if weights.sum() == 0 else weights / weights.sum()

    # --- SINGLE CACHED DOWNLOAD & UNIFIED ALIGNMENT ---
    with st.spinner("Đang tải và đồng bộ dữ liệu thị trường (cached)..."):
        raw_prices = download_all_prices(tuple(ticker_list), str(start_date))

    if raw_prices.empty:
        st.error("Không tải được dữ liệu từ Yahoo Finance. Vui lòng kiểm tra kết nối hoặc mã cổ phiếu.")
        st.stop()

    prices, warn_msg, err_msg = align_and_validate_prices(raw_prices, ticker_list)
    if warn_msg:
        st.warning(f"⚠️ {warn_msg}")
    if err_msg:
        st.error(f"❌ {err_msg}")
        st.stop()

    all_returns = prices.pct_change().dropna()
    asset_returns = all_returns[ticker_list]
    spy_returns = all_returns["SPY"]
    factor_returns = all_returns[FACTOR_ETFS]

    # --- SIMULATE PORTFOLIOS (Net & Gross with Rebalance + Cost) ---
    port_net, port_gross, port_to = simulate_portfolio(asset_returns, weights, rebal_freq, cost_bps)
    port_cum_net = (1.0 + port_net).cumprod()
    port_cum_gross = (1.0 + port_gross).cumprod()
    spy_cum = (1.0 + spy_returns).cumprod()

    # --- SHRINKAGE & OPTIMIZERS ---
    mu_shrunk = compute_shrunk_mu(asset_returns, shrink_lam)
    can_optimize = len(ticker_list) >= 2
    if can_optimize:
        opt = optimize_portfolios(asset_returns, mu_shrunk, rf, min_w, max_w)
        w_ms = opt["max_sharpe_w"]
        w_mv = opt["min_var_w"]
        ms_net, _, ms_to = simulate_portfolio(asset_returns, w_ms, rebal_freq, cost_bps)
        mv_net, _, mv_to = simulate_portfolio(asset_returns, w_mv, rebal_freq, cost_bps)
        ms_cum = (1.0 + ms_net).cumprod()
        mv_cum = (1.0 + mv_net).cumprod()
        mc_df = run_monte_carlo(mu_shrunk.values, opt["cov"], rf, n_portfolios=5000)
    else:
        st.info("ℹ️ Cần ít nhất 2 mã cổ phiếu để chạy Tối ưu hóa danh mục và Ma trận tương quan.")
        w_ms = w_mv = weights
        ms_net = mv_net = port_net
        ms_to = mv_to = port_to
        ms_cum = mv_cum = port_cum_net
        mc_df = None

    # --- UNIFIED REGIME ENGINE (1 Source of Truth) ---
    regime_df = compute_unified_regime(prices["SPY"], spy_returns, bull_th, bear_th, vol_q)
    current_regime = regime_df["Regime"].iloc[-1]
    current_score = float(regime_df["Regime_Score"].iloc[-1])

    eq_w = np.ones(len(ticker_list)) / len(ticker_list)
    strat_net, strat_to = simulate_regime_strategy(asset_returns, regime_df, w_ms, eq_w, rf, cost_bps)
    strat_cum = (1.0 + strat_net).cumprod()

    # --- 3-FACTOR OLS REGRESSION (MKT, SIZE, MOM) ---
    ols = run_3factor_ols(port_net, factor_returns, rf)
    mkt_beta = ols["betas"]["MKT"]
    treynor = (port_net.mean() * 252 - rf) / mkt_beta if abs(mkt_beta) > 1e-6 else 0.0

    # --- RISK & ROLLING METRICS (Unified sample) ---
    port_dd = port_cum_net / port_cum_net.cummax() - 1.0
    spy_dd = spy_cum / spy_cum.cummax() - 1.0
    roll_vol_port = port_net.rolling(20).std() * np.sqrt(252)
    roll_vol_spy = spy_returns.rolling(20).std() * np.sqrt(252)
    roll_beta_20 = (port_net.rolling(20).cov(spy_returns) / spy_returns.rolling(20).var()).dropna()
    mom_factor = ols["factor_df"]["MOM"]
    roll_mom_corr = port_net.reindex(mom_factor.index).rolling(20).corr(mom_factor).dropna()

    # --- SIGNALS (MA20 > MA50 on aligned prices, no extra downloads!) ---
    sig_df = pd.DataFrame(index=prices.index)
    for t in ticker_list:
        sig_df[t] = (prices[t].rolling(20).mean() > prices[t].rolling(50).mean()).astype(int)
    sig_df = sig_df.iloc[50:]
    port_sig_series = sig_df.mean(axis=1)
    final_signal = "BUY" if port_sig_series.iloc[-1] > 0.5 else "SELL"

    # --- 60-DAY ROLLING BETA MATRIX & ACTIVE ATTRIBUTION ---
    spy_var_60 = spy_returns.rolling(60).var()
    beta_60_matrix = pd.DataFrame({t: asset_returns[t].rolling(60).cov(spy_returns) / spy_var_60 for t in ticker_list})
    cum_active = (1.0 + (port_net - spy_returns)).cumprod()

    # --- SUMMARY RISK STATS TABLE ---
    port_stats = compute_risk_stats(port_net, rf, port_to)
    spy_stats = compute_risk_stats(spy_returns, rf, 0.0)
    stats_cols = {"Current (Net)": port_stats, "SPY Benchmark": spy_stats}
    if can_optimize:
        stats_cols["Max Sharpe (Net)"] = compute_risk_stats(ms_net, rf, ms_to)
        stats_cols["Min Variance (Net)"] = compute_risk_stats(mv_net, rf, mv_to)
    stats_df = pd.DataFrame(stats_cols)

    # =========================================================================
    # TOP KPI BAR (Compact, high-signal Bloomberg Header)
    # =========================================================================
    regime_badge = {"BULL": "🟢 BULL", "NEUTRAL": "🟡 NEUTRAL", "BEAR": "🔴 BEAR"}[current_regime]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Net CAGR", f"{port_stats['CAGR']*100:.2f}%", f"{(port_stats['CAGR'] - spy_stats['CAGR'])*100:+.2f}% vs SPY")
    k2.metric("Sharpe (Net)", f"{port_stats['Sharpe Ratio']:.2f}", f"{port_stats['Sharpe Ratio'] - spy_stats['Sharpe Ratio']:+.2f}")
    k3.metric("Max Drawdown", f"{port_stats['Max Drawdown']*100:.2f}%")
    k4.metric("3F Alpha (Ann.)", f"{ols['alpha_ann']*100:.2f}%", f"R² = {ols['r2']:.2f}")
    k5.metric("Unified Regime", regime_badge, f"Score: {current_score:.2f}")

    # =========================================================================
    # 5 TABS
    # =========================================================================
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Portfolio", "⚠️ Risk", "🚦 Signals", "🔄 Backtest", "📑 Factors"
    ])

    # -------------------------------------------------------------------------
    # TAB 1: PORTFOLIO
    # -------------------------------------------------------------------------
    with tab1:
        st.subheader("Portfolio & Risk Summary (Net of Costs)")
        st.dataframe(format_stats_table(stats_df), width="stretch")

        c_alloc1, c_alloc2 = st.columns(2)
        with c_alloc1:
            alloc_df = pd.DataFrame({"Ticker": ticker_list, "Weight": weights})
            fig_pie = px.pie(alloc_df, names="Ticker", values="Weight", hole=0.45, title="Current Allocation")
            fig_pie.update_layout(height=340, margin=dict(t=40, b=10))
            st.plotly_chart(fig_pie, width="stretch")

        with c_alloc2:
            if can_optimize:
                w_comp = pd.DataFrame({
                    "Current": weights * 100,
                    "Max Sharpe": w_ms * 100,
                    "Min Variance": w_mv * 100,
                }, index=ticker_list)
                fig_wbar = px.bar(w_comp, barmode="group", title="Allocation Comparison (%)")
                fig_wbar.update_layout(height=340, yaxis=dict(ticksuffix="%"), margin=dict(t=40, b=10))
                st.plotly_chart(fig_wbar, width="stretch")

        st.subheader("Optimized vs Current vs SPY (Growth of $1 — Net)")
        fig_opt = go.Figure()
        fig_opt.add_trace(go.Scatter(x=port_cum_net.index, y=port_cum_net, name="Current Portfolio (Net)", line=dict(width=2.5)))
        if can_optimize:
            fig_opt.add_trace(go.Scatter(x=ms_cum.index, y=ms_cum, name="Max Sharpe (Shrunk, Net)", line=dict(width=2.5)))
            fig_opt.add_trace(go.Scatter(x=mv_cum.index, y=mv_cum, name="Min Variance (Net)", line=dict(width=2, dash="dot")))
        fig_opt.add_trace(go.Scatter(x=spy_cum.index, y=spy_cum, name="SPY Benchmark", line=dict(width=1.8, dash="dash")))
        fig_opt.update_layout(height=380, yaxis_title="Growth of $1", hovermode="x unified", margin=dict(t=20))
        st.plotly_chart(fig_opt, width="stretch")

        if can_optimize and mc_df is not None:
            st.subheader("Monte Carlo Efficient Frontier (5,000 Vectorized Portfolios)")
            indiv_vols = np.sqrt(np.diag(opt["cov"]))
            cur_ret, cur_vol = float(weights @ mu_shrunk.values), float(np.sqrt(weights.T @ opt["cov"] @ weights))
            ms_ret, ms_vol, _ = opt["max_sharpe_stats"]
            mv_ret, mv_vol, _ = opt["min_var_stats"]

            fig_ef = px.scatter(mc_df, x="Volatility", y="Return", color="Sharpe", color_continuous_scale="Viridis", opacity=0.35)
            fig_ef.add_trace(go.Scatter(
                x=indiv_vols, y=mu_shrunk.values, mode="markers+text", text=ticker_list,
                textposition="top center", marker=dict(size=11, symbol="diamond", color="white", line=dict(width=1, color="black")),
                name="Individual Assets",
            ))
            fig_ef.add_trace(go.Scatter(x=[cur_vol], y=[cur_ret], mode="markers", marker=dict(size=15, symbol="circle", color="#00CC96"), name="Current Portfolio"))
            fig_ef.add_trace(go.Scatter(x=[mv_vol], y=[mv_ret], mode="markers", marker=dict(size=15, symbol="diamond", color="#FFA15A"), name="Min Variance"))
            fig_ef.add_trace(go.Scatter(x=[ms_vol], y=[ms_ret], mode="markers", marker=dict(size=20, symbol="star", color="red"), name="Max Sharpe"))
            fig_ef.update_layout(height=420, xaxis_title="Annual Volatility", yaxis_title="Expected Return (Shrunk)", margin=dict(t=20))
            st.plotly_chart(fig_ef, width="stretch")

    # -------------------------------------------------------------------------
    # TAB 2: RISK
    # -------------------------------------------------------------------------
    with tab2:
        r_left, r_right = st.columns(2)
        with r_left:
            st.subheader("Correlation Matrix")
            corr = all_returns[ticker_list + ["SPY"]].corr()
            fig_corr = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
            fig_corr.update_layout(height=360, margin=dict(t=20))
            st.plotly_chart(fig_corr, width="stretch")

        with r_right:
            st.subheader("Drawdown Comparison (Net vs SPY)")
            fig_dd = go.Figure()
            fig_dd.add_trace(go.Scatter(x=port_dd.index, y=port_dd * 100, fill="tozeroy", name="Portfolio Drawdown"))
            fig_dd.add_trace(go.Scatter(x=spy_dd.index, y=spy_dd * 100, name="SPY Drawdown", line=dict(dash="dash")))
            fig_dd.update_layout(height=360, yaxis=dict(ticksuffix="%"), hovermode="x unified", margin=dict(t=20))
            st.plotly_chart(fig_dd, width="stretch")

        r2_left, r2_right = st.columns(2)
        with r2_left:
            st.subheader("Rolling Volatility (20D Annualized)")
            fig_vol = go.Figure()
            fig_vol.add_trace(go.Scatter(x=roll_vol_port.index, y=roll_vol_port * 100, name="Portfolio Vol"))
            fig_vol.add_trace(go.Scatter(x=roll_vol_spy.index, y=roll_vol_spy * 100, name="SPY Vol", line=dict(dash="dash")))
            fig_vol.update_layout(height=340, yaxis=dict(ticksuffix="%"), hovermode="x unified", margin=dict(t=20))
            st.plotly_chart(fig_vol, width="stretch")

        with r2_right:
            st.subheader("Rolling Beta vs SPY (20D)")
            fig_beta = go.Figure()
            fig_beta.add_trace(go.Scatter(x=roll_beta_20.index, y=roll_beta_20, name="Rolling Beta (20D)"))
            fig_beta.add_hline(y=1.0, line_dash="dash", line_color="gray")
            fig_beta.update_layout(height=340, yaxis_title="Beta", hovermode="x unified", margin=dict(t=20))
            st.plotly_chart(fig_beta, width="stretch")

        st.subheader("Rolling Momentum Factor Exposure (Corr vs MTUM − SPY, 20D)")
        fig_mom = go.Figure()
        fig_mom.add_trace(go.Scatter(x=roll_mom_corr.index, y=roll_mom_corr, name="Momentum Exposure (Corr)"))
        fig_mom.add_hline(y=0.0, line_dash="dash", line_color="gray")
        fig_mom.update_layout(height=320, yaxis=dict(range=[-1, 1]), yaxis_title="Correlation", hovermode="x unified", margin=dict(t=20))
        st.plotly_chart(fig_mom, width="stretch")

    # -------------------------------------------------------------------------
    # TAB 3: SIGNALS
    # -------------------------------------------------------------------------
    with tab3:
        s1, s2 = st.columns([1, 3])
        with s1:
            st.subheader("Signal Engine")
            st.metric("Portfolio Signal (MA20 > MA50)", f"{'🟢 ' if final_signal == 'BUY' else '🔴 '}{final_signal}")
            st.metric("Active Breadth", f"{port_sig_series.iloc[-1] * 100:.0f}%")
        with s2:
            st.subheader("Average Portfolio Signal Breadth")
            fig_sig = go.Figure()
            fig_sig.add_trace(go.Scatter(x=port_sig_series.index, y=port_sig_series, mode="lines", name="Signal Score"))
            fig_sig.add_hline(y=0.5, line_dash="dash", line_color="gray")
            fig_sig.update_layout(height=280, yaxis=dict(range=[-0.05, 1.05]), hovermode="x unified", margin=dict(t=20))
            st.plotly_chart(fig_sig, width="stretch")

        st.subheader("Recent Signals per Asset (Last 20 Sessions)")
        st.dataframe(sig_df.replace({1: "BUY", 0: "SELL"}).tail(20), width="stretch")

    # -------------------------------------------------------------------------
    # TAB 4: BACKTEST & UNIFIED REGIME
    # -------------------------------------------------------------------------
    with tab4:
        b_left, b_right = st.columns(2)
        with b_left:
            st.subheader(f"Gross vs Net Performance ({rebal_label}, {cost_bps} bps)")
            fig_gn = go.Figure()
            fig_gn.add_trace(go.Scatter(x=port_cum_gross.index, y=port_cum_gross, name="Portfolio (Gross)", line=dict(dash="dot")))
            fig_gn.add_trace(go.Scatter(x=port_cum_net.index, y=port_cum_net, name="Portfolio (Net)", line=dict(width=2.5)))
            fig_gn.add_trace(go.Scatter(x=spy_cum.index, y=spy_cum, name="SPY", line=dict(dash="dash")))
            fig_gn.update_layout(height=360, yaxis_title="Growth of $1", hovermode="x unified", margin=dict(t=20))
            st.plotly_chart(fig_gn, width="stretch")

        with b_right:
            st.subheader("Daily Returns Distribution (Net)")
            fig_hist = px.histogram(port_net * 100, nbins=50, labels={"value": "Daily Return (%)"})
            fig_hist.update_layout(height=360, showlegend=False, margin=dict(t=20))
            st.plotly_chart(fig_hist, width="stretch")

        st.divider()
        st.subheader("Regime Switching Strategy (shift(1), BEAR → Cash @ Rf, Net of Cost)")
        strat_stats = compute_risk_stats(strat_net, rf, strat_to)
        rc1, rc2, rc3, rc4 = st.columns(4)
        rc1.metric("Strategy CAGR (Net)", f"{strat_stats['CAGR']*100:.2f}%")
        rc2.metric("Strategy Sharpe", f"{strat_stats['Sharpe Ratio']:.2f}")
        rc3.metric("Strategy Max DD", f"{strat_stats['Max Drawdown']*100:.2f}%")
        rc4.metric("Strategy Turnover", f"{strat_to*100:.1f}% / yr")

        fig_reg = go.Figure()
        fig_reg.add_trace(go.Scatter(x=strat_cum.index, y=strat_cum, name="Regime Strategy (Net)", line=dict(width=2.5)))
        fig_reg.add_trace(go.Scatter(x=port_cum_net.index, y=port_cum_net, name="Static Portfolio (Net)"))
        fig_reg.add_trace(go.Scatter(x=spy_cum.index, y=spy_cum, name="SPY", line=dict(dash="dash")))
        fig_reg.update_layout(height=360, yaxis_title="Growth of $1", hovermode="x unified", margin=dict(t=20))
        st.plotly_chart(fig_reg, width="stretch")

        rm_left, rm_right = st.columns(2)
        with rm_left:
            st.subheader("SPY Price Regime Map (Unified)")
            fig_map = px.scatter(
                regime_df, x=regime_df.index, y="SPY", color="Regime",
                color_discrete_map={"BULL": "#00CC96", "NEUTRAL": "#FFA15A", "BEAR": "#EF553B"},
            )
            fig_map.update_traces(marker=dict(size=5))
            fig_map.update_layout(height=340, xaxis_title="Date", yaxis_title="SPY Price", margin=dict(t=20))
            st.plotly_chart(fig_map, width="stretch")

        with rm_right:
            st.subheader("Regime Score History")
            fig_sc = go.Figure()
            fig_sc.add_trace(go.Scatter(x=regime_df.index, y=regime_df["Regime_Score"], mode="lines", name="Regime Score"))
            fig_sc.add_hline(y=bull_th, line_dash="dash", line_color="#00CC96")
            fig_sc.add_hline(y=bear_th, line_dash="dash", line_color="#EF553B")
            fig_sc.update_layout(height=340, yaxis=dict(range=[-0.05, 1.05]), hovermode="x unified", margin=dict(t=20))
            st.plotly_chart(fig_sc, width="stretch")

        with st.expander("📋 Xem 20 phiên Regime & Backtest gần nhất"):
            st.dataframe(regime_df[["SPY", "Trend", "Momentum", "CalmVol", "Regime_Score", "Regime"]].tail(20), width="stretch")

    # -------------------------------------------------------------------------
    # TAB 5: FACTORS (3-Factor Multivariate OLS + t-stat + 60D Heatmap)
    # -------------------------------------------------------------------------
    with tab5:
        st.subheader("3-Factor Multivariate OLS Regression (MKT, SIZE, MOM)")
        fm1, fm2, fm3, fm4 = st.columns(4)
        fm1.metric("Annualized Alpha", f"{ols['alpha_ann']*100:.2f}%", f"t = {ols['t_stats']['Alpha']:.2f}")
        fm2.metric("R² / Adj. R²", f"{ols['r2']:.2f}", f"Adj: {ols['adj_r2']:.2f}")
        fm3.metric("Treynor Ratio", f"{treynor:.2f}")
        fm4.metric("Unified Regime", regime_badge)

        f_left, f_right = st.columns(2)
        with f_left:
            tbl = ols["table"].copy()
            tbl["Estimate"] = [f"{tbl['Estimate'].iloc[0]*100:.2f}%"] + [f"{v:.3f}" for v in tbl["Estimate"].iloc[1:]]
            tbl["t-stat"] = tbl["t-stat"].map(lambda x: f"{x:.2f}")
            tbl["p-value"] = tbl["p-value"].map(lambda x: f"{x:.4f}")
            st.dataframe(tbl, width="stretch", hide_index=True)

        with f_right:
            beta_plot_df = ols["table"].iloc[1:].copy()
            fig_fb = px.bar(
                beta_plot_df, x="Factor", y="Estimate", color="Significant", text_auto=".2f",
                color_discrete_map={"Yes (95%)": "#00CC96", "No": "#7f7f7f"},
                title="Multivariate Factor Loadings (95% Significance)",
            )
            fig_fb.update_traces(textposition="outside")
            fig_fb.update_layout(height=340, margin=dict(t=40))
            st.plotly_chart(fig_fb, width="stretch")

        st.divider()
        fh_left, fh_right = st.columns(2)
        with fh_left:
            st.subheader("60-Day Rolling Beta Heatmap vs SPY")
            b60_clean = beta_60_matrix.dropna()
            if not b60_clean.empty:
                fig_heat = px.imshow(b60_clean.T, aspect="auto", color_continuous_scale="Viridis", labels=dict(x="Date", y="Ticker", color="Beta"))
                fig_heat.update_layout(height=340, margin=dict(t=20))
                st.plotly_chart(fig_heat, width="stretch")
            else:
                st.info("Cần ít nhất 60 phiên giao dịch để hiển thị 60-Day Rolling Beta Heatmap.")

        with fh_right:
            st.subheader("Active Return Attribution vs SPY (Net)")
            fig_attr = go.Figure()
            fig_attr.add_trace(go.Scatter(x=cum_active.index, y=cum_active, name="Cumulative Active Return"))
            fig_attr.add_hline(y=1.0, line_dash="dash", line_color="gray")
            fig_attr.update_layout(height=340, yaxis_title="Cumulative Active ($1)", hovermode="x unified", margin=dict(t=20))
            st.plotly_chart(fig_attr, width="stretch")

        # Non-overlapping Top / Bottom Beta Tickers
        if not b60_clean.empty and len(ticker_list) >= 2:
            latest_b = b60_clean.ffill().iloc[-1].sort_values(ascending=False)
            k_split = min(5, max(1, len(latest_b) // 2))
            tb1, tb2 = st.columns(2)
            with tb1:
                st.subheader(f"Highest Beta Names (Top {k_split})")
                st.dataframe(latest_b.head(k_split).to_frame("60D Beta").style.format("{:.2f}"), width="stretch")
            with tb2:
                st.subheader(f"Lowest Beta Names (Bottom {k_split})")
                st.dataframe(latest_b.tail(k_split).sort_values(ascending=True).to_frame("60D Beta").style.format("{:.2f}"), width="stretch")


if __name__ == "__main__":
    main()
