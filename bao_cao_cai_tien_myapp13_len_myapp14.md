# BÁO CÁO PHÂN TÍCH HẠN CHẾ VÀ QUY TRÌNH CẢI TIẾN HỆ THỐNG PORTFOLIO MANAGEMENT APP (`myapp13.py` $\rightarrow$ `myapp14.py`)

**Đối tượng phân tích:** Ứng dụng Web quản lý danh mục đầu tư theo phong cách Bloomberg Terminal xây dựng từ tài liệu gốc *Topic 2 - Portfolio Management App.pdf* (`myapp13.py`) và phiên bản nâng cấp (`myapp14.py`).  
**Mục tiêu cải tiến:** Khắc phục triệt để **6 hạn chế cốt lõi** về toán tài chính và hiệu năng của phiên bản gốc, đồng thời giữ nguyên ưu điểm **gọn nhẹ trong 1 file duy nhất, tốc độ phản hồi nhanh, trực quan và tương thích hoàn toàn với Streamlit**.

---

## PHẦN 1. TỔNG QUAN 6 VẤN ĐỀ CỐT LÕI CỦA PHIÊN BẢN GỐC (`myapp13.py`)

Phiên bản `myapp13.py` (1.015 dòng mã) đã hoàn thiện được giao diện 5 tab chức năng (*Portfolio, Risk, Signals, Backtest, Factors*). Tuy nhiên, khi đi sâu kiểm tra tính đúng đắn về mặt định lượng và kiến trúc phần mềm, hệ thống bộc lộ 6 vấn đề lớn làm sai lệch kết quả phân tích và giảm trải nghiệm sử dụng:

### 1.1. Lợi suất kỳ vọng chỉ là trung bình lịch sử, rất nhiễu
Ở `myapp13.py` (dòng 82), kỳ vọng lợi suất năm của từng cổ phiếu được tính trực tiếp bằng trung bình cộng lợi suất ngày nhân với 252 phiên (`mean_returns = returns.mean() * 252`). Trong thống kê tài chính, trung bình mẫu lịch sử (*sample mean*) có phương sai ước lượng cực lớn và rất nhạy với các giai đoạn tăng/giảm đột biến cục bộ, khiến kết quả dự báo bị lệch pha mạnh so với kỳ vọng dài hạn.

### 1.2. Tối ưu Sharpe không ổn định, cho ra phân bổ phi thực tế
Bộ tối ưu Mean-Variance của `myapp13.py` tồn tại nhiều điểm thiếu ổn định:
* **Thiếu lãi suất phi rủi ro ($R_f$):** Công thức Sharpe trong hàm `portfolio_performance` (dòng 100) tính bằng `returns / volatility` (tức ngầm đặt $R_f = 0\%$), không phản ánh đúng chi phí cơ hội của tiền mặt trong bối cảnh lãi suất thay đổi.
* **Ràng buộc cứng nhắc và thiếu danh mục tham chiếu rủi ro tối thiểu:** Chỉ đặt trần cứng `max_weight = 0.5` (dòng 114), không có cận dưới `min_weight`, không có danh mục *Min Variance* để đối chiếu. Với danh mục ít mã hoặc có một mã tăng nóng, bộ tối ưu dễ cho tỷ trọng cực đoan.
* **Hiệu năng Monte Carlo chậm và biểu đồ bị ẩn:** Mô phỏng 5.000 danh mục sử dụng vòng lặp `for` tuần tự bằng Python (dòng 147–162); đồng thời biểu đồ quan trọng nhất là `fig_opt` (*"Optimized vs Current vs SPY"*, dòng 532–573) được khởi tạo đầy đủ nhưng bị gọi nhầm thành `st.plotly_chart(fig, ...)` ở dòng 575 nên không bao giờ hiển thị.

### 1.3. Mô hình Regime dựa trên quy tắc rời rạc, chưa chặt chẽ về mặt thống kê
Phiên bản cũ tồn tại đồng thời **hai định nghĩa Regime mâu thuẫn** và nhiều lỗi thời gian (*time-alignment errors*):
* **Mâu thuẫn nội tại:** Tab *Portfolio* và Tab *Factors* hiển thị `current_regime` (`RISK ON` / `RISK OFF` dựa trên `SPY > MA200`, `QQQ > MA200`, `^VIX < 20`), trong khi Tab *Backtest* sử dụng `regime_state` (`BULL` / `NEUTRAL` / `BEAR`). Trên cùng một tập dữ liệu, giao diện có thể báo `RISK OFF` ở Tab 1 nhưng lại báo `BULL` ở Tab 4.
* **Lỗi nhìn trước tương lai (*Look-ahead Bias*) và lệch chỉ mục:** Ngưỡng biến động dùng phân vị toàn mẫu `spy_vol_regime.quantile(0.7)` (dòng 256). Nghiêm trọng hơn, chuỗi `regime_state` bị cắt bớt ~200 phiên đầu do đường `MA200`, nhưng vòng lặp backtest (dòng 316–325) lại truy cập theo chỉ số mảng `regime_state[i]`, làm **lệch mốc thời gian giao dịch gần 1 năm**, đồng thời dùng tín hiệu đóng cửa ngày $t$ để giao dịch ngay trong ngày $t$ (thiếu `shift(1)`).
* **Trạng thái phòng thủ thiếu thực tế:** Khi thị trường rơi vào `BEAR`, `bear_weights = np.zeros(...)` (dòng 310) đưa danh mục về tiền mặt với lợi suất `0%`, bỏ qua lãi suất phi rủi ro $R_f$.

### 1.4. Bỏ qua phí giao dịch, slippage và turnover
Tại dòng 75, `portfolio_returns = returns.dot(weights)` tính lợi suất danh mục bằng tích vô hướng cố định mỗi ngày. Phép tính này ngầm giả định nhà đầu tư **tái cân bằng danh mục về đúng tỷ trọng mục tiêu hằng ngày** với **chi phí giao dịch và trượt giá bằng 0** (`0 bps`). Trong thực tế, việc tái cân bằng liên tục làm phát sinh vòng quay vốn (*turnover*) rất lớn và bào mòn đáng kể lợi suất thực nhận (*Net Return*).

### 1.5. CAPM và phân tích nhân tố khá đơn giản
Phân hệ *Factors* ở `myapp13.py` chỉ dừng lại ở mức mô tả sơ khai:
* **Đa cộng tuyến nghiêm trọng:** Tính 4 hệ số Beta đơn biến riêng rẽ (`cov / var`) cho `SPY`, `QQQ`, `IWM` và `^VIX` (dòng 208–217). Do `SPY`, `QQQ`, `IWM` có mức tương quan chéo rất cao, biểu đồ Beta đơn biến dễ gây hiểu nhầm về nguồn gốc rủi ro.
* **Thiếu kiểm định thống kê:** Không có các chỉ số chuẩn của kinh tế lượng như $t\text{-stat}$, $p\text{-value}$ hay hệ số xác định $R^2$ để đánh giá Alpha hay Beta có ý nghĩa thống kê hay chỉ là nhiễu.
* **Đo sai bản chất nhân tố Momentum:** Chỉ số *"Momentum Exposure"* (dòng 372, 420) lấy tương quan trượt giữa lợi suất danh mục và lợi suất 12 ngày của chính `SPY` — đây là mức tự tương quan với xu hướng thị trường chứ không phải độ phơi nhiễm với nhân tố Momentum (*cross-sectional / factor momentum*).

### 1.6. Tải dữ liệu Yahoo Finance lặp đi lặp lại, làm chậm ứng dụng
Trong mỗi lần người dùng thao tác trên giao diện, `myapp13.py` kích hoạt lại toàn bộ script từ đầu và thực hiện **tối thiểu 4 lần gọi `yf.download(...)` độc lập**:
1. Dòng 60: Tải giá các mã trong danh mục (`ticker_list`).
2. Dòng 175: Tải lại `SPY` làm benchmark.
3. Dòng 195: Tải tiếp nhóm `["SPY", "QQQ", "IWM", "^VIX"]` (tải trùng `SPY` lần thứ hai).
4. Dòng 439: Chạy vòng lặp `for t in ticker_list:` để tải lại từng mã cổ phiếu một lần nữa chỉ để tính tín hiệu `MA20/MA50`.

Việc **không sử dụng `@st.cache_data`** và **không bọc sidebar trong `st.form`** khiến mỗi cú kéo thanh trượt tỷ trọng đều kích hoạt tải lại mạng nhiều lần, gây giật lag nghiêm trọng và dễ bị Yahoo Finance chặn kết nối (*rate-limit*). Ngoài ra, lệnh `.dropna()` âm thầm cắt ngắn lịch sử khi có mã IPO muộn mà không cảnh báo người dùng.

---

## PHẦN 2. QUY TRÌNH GIẢI QUYẾT KHUYẾT ĐIỂM TRONG `myapp14.py`

Triết lý cải tiến của phiên bản `myapp14.py` (729 dòng mã, gọn hơn ~28% so với bản cũ) là **đơn giản hóa phương pháp xử lý toán học nhưng giải quyết trúng bản chất từng khuyết điểm**, ưu tiên các phép tính vector hóa (`NumPy`, `SciPy`, `Pandas`) để đảm bảo ứng dụng chạy mượt mà trên Streamlit mà không cần thêm mô hình học máy nặng nề dễ gây *overfitting*.

---

### Bước 1: Giải quyết vấn đề tải dữ liệu lặp lại & đồng bộ mẫu (`Data Engine`)

#### Mã nguồn cải tiến (`myapp14.py`, dòng 24–65 & 364–386):
```python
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
    return prices.dropna(how="all")
```
```python
# Trong giao diện Sidebar (dòng 364–386):
with st.form("portfolio_config_form"):
    start_date = st.date_input("Start Date", date(2023, 1, 1))
    rf_pct = st.number_input("Risk-Free Rate (%)", min_value=0.0, max_value=15.0, value=4.0, step=0.25)
    ...
    submitted = st.form_submit_button("🚀 Apply Settings", width="stretch")
```

#### Lý giải thiết kế:
* **Gom về 1 lần tải duy nhất & Caching 1 giờ:** Toàn bộ cổ phiếu danh mục, benchmark `SPY` và 3 ETF nhân tố được tải trong đúng **1 request duy nhất** và lưu trong `@st.cache_data(ttl=3600)`. Các tab *Signals* (`MA20/MA50`), *Regime* và *Factors* đều tái sử dụng chung bảng giá này.
* **Chống giật lag bằng `st.form`:** Người dùng có thể điều chỉnh đồng thời nhiều thanh trượt tỷ trọng, tần suất tái cân bằng, phí giao dịch và tham số tối ưu mà ứng dụng không chạy lại giữa chừng; mọi tính toán chỉ thực thi một lượt khi bấm `🚀 Apply Settings`.
* **Kiểm soát cắt ngắn dữ liệu (`align_and_validate_prices`):** Hệ thống kiểm tra `first_valid_index()` của từng mã; nếu một mã IPO muộn làm co ngắn chuỗi lịch sử chung quá 14 ngày, hệ thống hiển thị cảnh báo `st.warning` nêu rõ tên mã giới hạn và ngày bắt đầu thực tế, đồng thời bảo vệ an toàn khi rỗng input hoặc dưới 60 phiên giao dịch.

---

### Bước 2: Giải quyết nhiễu lợi suất kỳ vọng bằng *Grand-Mean Shrinkage*

#### Mã nguồn cải tiến (`myapp14.py`, dòng 71–74):
```python
def compute_shrunk_mu(returns: pd.DataFrame, lam: float = 0.3) -> pd.Series:
    """Grand-Mean Shrinkage: mu = (1 - lam) * mu_hist + lam * mu_hist.mean()"""
    mu_hist = returns.mean() * 252
    return (1.0 - lam) * mu_hist + lam * mu_hist.mean()
```

#### Lý giải thiết kế:
* Thay vì áp dụng các mô hình phức tạp đòi hỏi ma trận quan điểm chủ quan như Black-Litterman, phương pháp **Grand-Mean Shrinkage** áp dụng tư tưởng ước lượng co rút James-Stein bằng một công thức tuyến tính duy nhất:
  $$\mu = (1 - \lambda)\cdot \mu_{\text{hist}} + \lambda \cdot \overline{\mu}_{\text{hist}}$$
* Với hệ số co rút $\lambda \in [0, 1]$ điều khiển trực tiếp qua thanh trượt (mặc định `0.30`):
  * Khi $\lambda = 0$: giữ nguyên trung bình lịch sử thô.
  * Khi $\lambda$ tăng dần về $1$: kỳ vọng lợi suất của các mã tăng/giảm đột biến được kéo dần về mức trung bình chung của cả rổ tài sản, làm giảm rõ rệt sai số ước lượng (*estimation error*) trước khi đưa vào bộ tối ưu Markowitz.

---

### Bước 3: Ổn định bộ tối ưu Sharpe & Vector hóa Monte Carlo

#### Mã nguồn cải tiến (`myapp14.py`, dòng 77–123):
```python
def optimize_portfolios(returns: pd.DataFrame, mu: pd.Series, rf: float, min_w: float, max_w: float):
    """Compute Max Sharpe & Min Variance with safe min/max bounds."""
    n = returns.shape[1]
    cov = returns.cov().values * 252
    mu_vec = mu.values

    # Đảm bảo miền ràng buộc luôn khả thi: min_w <= 1/n <= max_w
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
    ...
    res_minv = minimize(lambda w: perf(w)[1], w0, method="SLSQP", bounds=bounds, constraints=constraints)
    ...
```
```python
def run_monte_carlo(mu_vec: np.ndarray, cov: np.ndarray, rf: float, n_portfolios: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Vectorized 3-line Monte Carlo simulation."""
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.ones(len(mu_vec)), size=n_portfolios)
    mc_ret = W @ mu_vec
    mc_vol = np.sqrt(np.einsum("ij,jk,ik->i", W, cov, W))
    mc_sharpe = np.where(mc_vol > 0, (mc_ret - rf) / mc_vol, 0.0)
    return pd.DataFrame({"Return": mc_ret, "Volatility": mc_vol, "Sharpe": mc_sharpe})
```

#### Lý giải thiết kế:
* **Tối ưu hóa có kiểm soát & bổ sung Min Variance:** Đưa lãi suất phi rủi ro `rf` vào đúng tử số Sharpe `(ret - rf) / vol`, bổ sung danh mục **Min Variance** (giảm thiểu rủi ro thuần túy, không phụ thuộc vào nhiễu của `mu`) và áp dụng chặn biên trên/dưới linh hoạt (`safe_min <= 1/n <= safe_max`) để chống phân bổ cực đoan mà vẫn đảm bảo thuật toán `SLSQP` luôn hội tụ.
* **Vector hóa 5.000 danh mục trong 3 dòng:** Dùng phân phối **Dirichlet** sinh ma trận trọng số `W` có tổng mỗi hàng bằng 1, kết hợp phép nhân tensor `np.einsum("ij,jk,ik->i", W, cov, W)` tính độ lệch chuẩn của toàn bộ 5.000 danh mục cùng lúc, thay thế hoàn toàn vòng lặp `for` chậm chạp ở bản cũ.
* **Khôi phục trực quan hóa:** Hiển thị đầy đủ biểu đồ tăng trưởng `fig_opt` (*Current vs Max Sharpe vs Min Variance vs SPY*) và đánh dấu rõ vị trí *Current Portfolio* cùng *Min Variance* trên đường biên hiệu quả (*Efficient Frontier*).

---

### Bước 4: Đưa tái cân bằng, trượt giá & phí giao dịch vào mô phỏng (`simulate_portfolio`)

#### Mã nguồn cải tiến (`myapp14.py`, dòng 126–167):
```python
def simulate_portfolio(returns: pd.DataFrame, target_w: np.ndarray, freq: str = "M", cost_bps: float = 10.0):
    """Simulate portfolio with weight drift, periodic rebalancing, and transaction costs (turnover * cost_bps)."""
    cost_rate = cost_bps / 10000.0
    ...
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
```

#### Lý giải thiết kế:
* **Phản ánh đúng cơ chế thị trường:** Giữa các kỳ tái cân bằng, tỷ trọng thực tế của từng mã tự động trôi theo biến động giá (`cur * (1 + row) / (1 + r)`).
* **Tùy chọn tần suất & đo lường ma sát giao dịch:** Hỗ trợ 4 chế độ (`Monthly`, `Quarterly`, `None - Buy & Hold`, `Daily`). Tại mỗi kỳ tái cân bằng, vòng quay một chiều `to = 0.5 * sum(|target_w - cur|)` được nhân với chi phí giao dịch + trượt giá (`cost_bps / 10000`) và khấu trừ trực tiếp để tạo chuỗi **Net Return** bên cạnh **Gross Return**, đồng thời tổng hợp chỉ số **Annual Turnover** trong bảng đánh giá hiệu suất.

---

### Bước 5: Thống nhất Regime Engine & Loại bỏ hoàn toàn Look-ahead Bias

#### Mã nguồn cải tiến (`myapp14.py`, dòng 205–278):
```python
def compute_unified_regime(spy_price, spy_returns, bull_th=0.66, bear_th=0.33, vol_q=0.70) -> pd.DataFrame:
    ma_long_win = 200 if len(spy_price) >= 210 else 50
    ma50 = spy_price.rolling(50, min_periods=20).mean()
    ma_long = spy_price.rolling(ma_long_win, min_periods=20).mean()
    trend_sig = (ma50 > ma_long).astype(float) if ma_long_win == 200 else (spy_price > ma50).astype(float)

    mom_sig = (spy_price.pct_change(12) > 0).astype(float)
    vol20 = spy_returns.rolling(20).std() * np.sqrt(252)
    # Phân vị trượt 252 phiên ngăn chặn look-ahead bias
    vol_thresh = vol20.rolling(252, min_periods=20).quantile(vol_q)
    vol_sig = (vol20 < vol_thresh).astype(float)

    df = pd.concat([spy_price, trend_sig, mom_sig, vol_sig], axis=1).dropna()
    df.columns = ["SPY", "Trend", "Momentum", "CalmVol"]
    df["Regime_Score"] = df[["Trend", "Momentum", "CalmVol"]].mean(axis=1)
    df["Regime"] = np.where(df["Regime_Score"] > bull_th, "BULL", np.where(df["Regime_Score"] < bear_th, "BEAR", "NEUTRAL"))
    return df
```
```python
def simulate_regime_strategy(asset_returns, regime_df, bull_w, neutral_w, rf=0.02, cost_bps=10.0):
    common_idx = asset_returns.index.intersection(regime_df.index)
    rets = asset_returns.loc[common_idx]
    # shift(1): trạng thái ngày hôm qua quyết định tỷ trọng ngày hôm nay
    lagged_regime = regime_df.loc[common_idx, "Regime"].shift(1).fillna("NEUTRAL")
    ...
    if state == "BEAR":
        r_gross = rf_daily       # Tiền mặt hưởng lãi suất Rf
        cur_w = bear_w.copy()
    ...
    net_list.append(r_gross - to * cost_rate)
```

#### Lý giải thiết kế:
* **Tại sao vẫn giữ cấu trúc rule-based có hiệu chỉnh thống kê thay vì dùng HMM?** Mô hình Markov ẩn (HMM) thường chậm, dễ mất ổn định khi số lượng mẫu lịch sử ngắn (như từ 2023 đến nay) và có xu hướng gán lại nhãn quá khứ (*smoothed probabilities*). Việc giữ nguyên cấu trúc 3 tín hiệu trực quan (`Trend`, `Momentum`, `CalmVol`) nhưng sửa 4 lỗi căn bản giúp hệ thống vừa nhẹ, giải thích được rõ ràng, vừa chuẩn xác:
  1. **Một nguồn chân lý duy nhất (`1 Source of Truth`):** Xóa bỏ xung đột giữa `RISK ON/OFF` và `BULL/BEAR`.
  2. **Ước lượng phân vị trượt (`rolling(252).quantile(vol_q)`):** Tại ngày $t$, ngưỡng biến động chỉ tính dựa trên dữ liệu 1 năm trở về trước, thay vì nhìn trước tương lai cả mẫu.
  3. **Khớp đúng chỉ mục ngày + `shift(1)`:** Loại bỏ hoàn toàn lỗi lệch mảng ~200 ngày của `myapp13.py` và đảm bảo chỉ dùng thông tin đóng cửa hôm qua để phân bổ vốn hôm nay.
  4. **Phòng thủ thực tế + kiểm tra độ nhạy:** Trạng thái `BEAR` cho tiền mặt hưởng lãi suất `rf / 252.0` (có trừ phí chuyển trạng thái), và cả 3 ngưỡng (`bull_th`, `bear_th`, `vol_q`) đều được đưa ra thành thanh trượt để người dùng thử nghiệm độ nhạy.

---

### Bước 6: Nâng cấp lên mô hình hồi quy đa biến 3 nhân tố OLS (`run_3factor_ols`)

#### Mã nguồn cải tiến (`myapp14.py`, dòng 281–323):
```python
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
    ...
```

#### Lý giải thiết kế:
* **Khử đa cộng tuyến bằng chênh lệch ETF thanh khoản cao:** Thay vì hồi quy riêng lẻ `SPY`, `QQQ`, `IWM` hoặc phải tải bộ dữ liệu Fama-French từ nguồn ngoài chậm chạp, `myapp14.py` cấu trúc 3 nhân tố trực giao hơn ngay từ các ETF chuẩn: **MKT** (`SPY - Rf/252`), **SIZE** (`IWM - SPY`) và **MOM** (`MTUM - SPY` — đo đúng phần bù động lượng thay thế cho tín hiệu trễ của `SPY` ở bản 13).
* **Đánh giá độ tin cậy thống kê:** Hồi quy đa biến bằng `np.linalg.lstsq` và kiểm định t-Student bằng `scipy.stats.t` cung cấp đầy đủ bảng **Estimate**, **t-stat**, **p-value**, **$R^2$ / Adjusted $R^2$**, đồng thời tô màu trực quan trên biểu đồ để người dùng nhận diện ngay những hệ số thực sự có ý nghĩa thống kê ở mức tin cậy **95%** (`|t| >= 1.96`).

---

## PHẦN 3. BẢNG SO SÁNH CHI TIẾT HAI PHIÊN BẢN (`myapp13.py` vs `myapp14.py`)

| Tiêu chí (theo 6 vấn đề) | Phiên bản gốc (`myapp13.py`) | Phiên bản nâng cấp (`myapp14.py`) | Giá trị vượt trội của bản nâng cấp |
| :--- | :--- | :--- | :--- |
| **1. Ước lượng lợi suất kỳ vọng** | Dùng trung bình mẫu lịch sử thô (`returns.mean() * 252`), nhiễu cao. | Áp dụng **Grand-Mean Shrinkage** qua `compute_shrunk_mu` với thanh trượt $\lambda$ (`0.0 – 1.0`, mặc định `0.30`). | Giảm sai số ước lượng mẫu nhỏ, hạn chế tình trạng chạy theo mã tăng nóng cục bộ. |
| **2. Tối ưu Sharpe & Frontier** | Sharpe bỏ qua $R_f$; chỉ có Max Sharpe với trần cứng `0.5`; Monte Carlo dùng vòng lặp `for` 5.000 lần; biểu đồ `fig_opt` bị ẩn. | Tối ưu **Max Sharpe (có $R_f$)** + **Min Variance**, ràng buộc `min_w`/`max_w` an toàn; Monte Carlo vector hóa 3 dòng (`dirichlet` + `einsum`); hiển thị đủ `fig_opt` & các điểm chuẩn trên Frontier. | Cho tỷ trọng thực tế và đa dạng hóa hơn; chạy nhanh hơn rõ rệt; người dùng thấy rõ vị trí danh mục hiện tại so với biên hiệu quả. |
| **3. Mô hình Regime & Backtest** | Hai khái niệm mâu thuẫn (`RISK ON/OFF` vs `BULL/BEAR`); phân vị toàn mẫu; lệch chỉ mục gần 200 phiên; thiếu `shift(1)`; `BEAR` giữ tiền mặt 0%. | **1 Regime Engine thống nhất**; phân vị trượt 252 phiên (`rolling(252)`); khớp ngày và trễ `shift(1)`; `BEAR` hưởng lãi suất `Rf`; tùy chỉnh 3 ngưỡng bằng slider. | Loại bỏ hoàn toàn *look-ahead bias* và lỗi lệch thời gian, kết quả backtest phản ánh đúng điều kiện thực thi. |
| **4. Phí giao dịch, Slippage & Turnover** | Bỏ qua hoàn toàn (`returns.dot(weights)` tương đương tái cân bằng mỗi ngày với chi phí `0 bps`). | Tùy chọn tần suất tái cân bằng (`M / Q / None / D`), mô phỏng trôi tỷ trọng, tính **Annual Turnover** và trừ `turnover * cost_bps`. | Tách bạch rõ **Gross Return** và **Net Return**, đánh giá trung thực hiệu quả đầu tư sau chi phí. |
| **5. CAPM & Phân tích nhân tố** | 4 beta đơn biến cộng tuyến (`SPY, QQQ, IWM, VIX`); không có kiểm định thống kê; Momentum là tự tương quan trễ 12 ngày của `SPY`. | **Hồi quy đa biến OLS 3 nhân tố** (`MKT`, `SIZE`, `MOM` qua `MTUM - SPY`) kèm `t-stat`, `p-value`, `$R^2$`, tô màu ý nghĩa 95%. | Khử đa cộng tuyến, tách bạch đúng Alpha thuần và độ nhạy thực sự với nhân tố Quy mô & Động lượng. |
| **6. Tốc độ tải dữ liệu & Kiến trúc** | Gọi `yf.download` $\ge 4$ lần mỗi lần kéo slider, không cache, không `st.form`, 1.015 dòng viết trộn lẫn khó kiểm thử. | **1 lần `yf.download` duy nhất + `@st.cache_data` + `st.form`**; cảnh báo cắt ngắn ngày khi có mã IPO muộn; 729 dòng tách hàm thuần (vượt qua **9/9 unit tests Pytest**). | Triệt tiêu độ trễ khi thao tác UI, tránh nghẽn API Yahoo Finance và đảm bảo độ tin cậy toán học qua kiểm thử tự động. |

---

## PHẦN 4. KIỂM CHỨNG KỸ THUẬT VÀ KẾT LUẬN

Toàn bộ phần lõi tính toán định lượng của `myapp14.py` đã được tách thành các hàm độc lập và kiểm chứng tự động bằng bộ kiểm thử đơn vị trong `tests/test_myapp14.py` với kết quả **9/9 bài kiểm thử đều đạt (`PASSED`)**, xác nhận:
1. Công thức co rút lợi suất *Grand-Mean Shrinkage* hoạt động đúng với mọi $\lambda \in [0, 1]$.
2. Bộ tối ưu *Max Sharpe* và *Min Variance* tuân thủ chặt chẽ tổng tỷ trọng bằng `1.0` và biên `min_w` / `max_w`.
3. Mô phỏng Monte Carlo vector hóa luôn sinh đủ 5.000 danh mục hợp lệ trong không gian khả thi.
4. Cơ chế mô phỏng tái cân bằng khấu trừ chính xác chi phí `turnover * cost_bps` (`Net Return <= Gross Return` khi có phí và tái cân bằng).
5. Bảng chỉ số rủi ro tính đầy đủ 10 thước đo chuẩn (`Total Return`, `CAGR`, `Annual Volatility`, `Sharpe`, `Sortino`, `Max Drawdown`, `Calmar`, `VaR 95%`, `CVaR 95%`, `Annual Turnover`).
6. Mô hình Regime hợp nhất và backtest có `shift(1)` xử lý trơn tru cả chuỗi ngắn lẫn chuỗi dài, đưa tiền mặt `BEAR` về hưởng đúng lãi suất `Rf`.
7. Thuật toán hồi quy đa biến OLS 3 nhân tố khôi phục chính xác các hệ số Alpha/Beta giả lập đã biết.
8. Cơ chế đồng bộ dữ liệu phát hiện và phát cảnh báo chính xác khi có mã cổ phiếu niêm yết muộn làm co ngắn khoảng thời gian chung.

Như vậy, phiên bản nâng cấp `myapp14.py` đã hoàn thành trọn vẹn mục tiêu biến một nguyên mẫu (*prototype*) minh họa thành một ứng dụng quản lý danh mục **chuẩn xác về toán tài chính, gọn nhẹ về mã nguồn và tối ưu về hiệu năng trải nghiệm**.
