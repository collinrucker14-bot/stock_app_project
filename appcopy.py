# app.py — FDA2 Interactive Portfolio Analytics Application
# ============================================================
# Run locally:  uv run streamlit run app.py
# Deploy:       push to GitHub, then connect at share.streamlit.io
# ============================================================

import math
import warnings
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from scipy import stats
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

# ── Page configuration ────────────────────────────────────────────────────────
# Must be the FIRST Streamlit call in the script.
st.set_page_config(
    page_title="Portfolio Analytics",
    page_icon="📈",
    layout="wide",
)

# ═════════════════════════════════════════════════════════════════════════════
#  CONSTANTS
# ═════════════════════════════════════════════════════════════════════════════
TRADING_DAYS_PER_YEAR = 252          # annualization factor
BENCHMARK_TICKER      = "^GSPC"      # S&P 500 — benchmark only, never optimized
MIN_TICKERS           = 3
MAX_TICKERS           = 10
MIN_DATE_RANGE_YEARS  = 2

# ═════════════════════════════════════════════════════════════════════════════
#  CACHED DATA DOWNLOAD
# ═════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False, ttl=3600)
def download_prices(tickers: tuple, start: date, end: date) -> pd.DataFrame:
    """
    Download adjusted closing prices for the given tickers plus the S&P 500.
    Returns a DataFrame of adjusted close prices (columns = tickers + '^GSPC').
    Missing / failed tickers are dropped and reported via a returned list.
    """
    all_tickers   = list(tickers) + [BENCHMARK_TICKER]
    failed        = []    # tickers that returned no usable data
    frames        = {}    # {ticker: pd.Series of adj close}

    for tkr in all_tickers:
        try:
            raw = yf.download(tkr, start=start, end=end,
                              progress=False, auto_adjust=True)
            if raw.empty:
                failed.append(tkr)
                continue
            # Flatten multi-level columns that yfinance sometimes returns
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            close_series = raw["Close"].squeeze()  # ensure 1-D Series
            frames[tkr] = close_series
        except Exception:
            failed.append(tkr)

    if not frames:
        return pd.DataFrame(), failed

    prices_df = pd.DataFrame(frames)

    # ── Handle partial data ────────────────────────────────────────────────
    # Drop any stock-ticker (not benchmark) with > 5 % missing values.
    dropped = []
    cols_to_check = [c for c in prices_df.columns if c != BENCHMARK_TICKER]
    for col in cols_to_check:
        if prices_df[col].isna().all():
            dropped.append(col)
            prices_df.drop(columns=col, inplace=True)
    failed.extend(dropped)

    # Forward-fill minor gaps first, then truncate to overlapping date range
    prices_df.ffill(inplace=True)
    prices_df.dropna(inplace=True)

    # Check for remaining missing values after truncation
    threshold = 0.05 * len(prices_df)
    dropped2 = []
    cols_to_check = [c for c in prices_df.columns if c != BENCHMARK_TICKER]
    for col in cols_to_check:
        if prices_df[col].isna().sum() > threshold:
            dropped2.append(col)
            prices_df.drop(columns=col, inplace=True)
    failed.extend(dropped2)

    return prices_df, failed


# ═════════════════════════════════════════════════════════════════════════════
#  FINANCIAL CALCULATION HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def compute_simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute simple (arithmetic) daily returns from price DataFrame."""
    return prices.pct_change().dropna()


def annualized_return(daily_returns: pd.Series) -> float:
    """Mean daily return × 252."""
    return float(daily_returns.mean() * TRADING_DAYS_PER_YEAR)


def annualized_volatility(daily_returns: pd.Series) -> float:
    """Daily std × √252."""
    return float(daily_returns.std() * math.sqrt(TRADING_DAYS_PER_YEAR))


def sharpe_ratio(daily_returns: pd.Series, rf_annual: float) -> float:
    """(Ann. return − rf) / Ann. volatility. rf_annual is the annualized rate."""
    ann_ret  = annualized_return(daily_returns)
    ann_vol  = annualized_volatility(daily_returns)
    if ann_vol == 0:
        return float("nan")
    return (ann_ret - rf_annual) / ann_vol


def sortino_ratio(daily_returns: pd.Series, rf_annual: float) -> float:
    """
    (Ann. return − rf) / Downside deviation.
    Downside deviation uses only returns below the daily risk-free rate.
    """
    rf_daily       = rf_annual / TRADING_DAYS_PER_YEAR
    ann_ret        = annualized_return(daily_returns)
    downside       = daily_returns[daily_returns < rf_daily]
    if len(downside) == 0:
        return float("nan")
    downside_dev   = float(np.sqrt((downside ** 2).mean()) * math.sqrt(TRADING_DAYS_PER_YEAR))
    if downside_dev == 0:
        return float("nan")
    return (ann_ret - rf_annual) / downside_dev


def max_drawdown(daily_returns: pd.Series) -> float:
    """Maximum peak-to-trough percentage drawdown."""
    cum_wealth   = (1 + daily_returns).cumprod()
    rolling_peak = cum_wealth.cummax()
    drawdown_ser = (cum_wealth - rolling_peak) / rolling_peak
    return float(drawdown_ser.min())


def drawdown_series(daily_returns: pd.Series) -> pd.Series:
    """Return the full drawdown time-series (for plotting)."""
    cum_wealth   = (1 + daily_returns).cumprod()
    rolling_peak = cum_wealth.cummax()
    return (cum_wealth - rolling_peak) / rolling_peak


def portfolio_return(weights: np.ndarray, mean_returns: np.ndarray) -> float:
    """Annualized portfolio return given weight vector and mean daily returns."""
    return float(np.dot(weights, mean_returns) * TRADING_DAYS_PER_YEAR)


def portfolio_volatility(weights: np.ndarray, cov_matrix: np.ndarray) -> float:
    """Annualized portfolio volatility: √(wᵀ Σ w) × √252."""
    port_variance = np.dot(weights, np.dot(cov_matrix, weights))
    return float(math.sqrt(max(port_variance, 0.0) * TRADING_DAYS_PER_YEAR))


def portfolio_sharpe(weights: np.ndarray,
                     mean_returns: np.ndarray,
                     cov_matrix: np.ndarray,
                     rf_annual: float) -> float:
    """Sharpe ratio for a portfolio given weights."""
    p_ret = portfolio_return(weights, mean_returns)
    p_vol = portfolio_volatility(weights, cov_matrix)
    if p_vol == 0:
        return float("nan")
    return (p_ret - rf_annual) / p_vol


def portfolio_sortino(weights: np.ndarray,
                      returns_df: pd.DataFrame,
                      rf_annual: float) -> float:
    """Sortino ratio for a portfolio — uses actual portfolio return series."""
    port_ret_series = returns_df.dot(weights)
    return sortino_ratio(port_ret_series, rf_annual)


def portfolio_max_drawdown(weights: np.ndarray, returns_df: pd.DataFrame) -> float:
    """Max drawdown for a portfolio."""
    port_ret_series = returns_df.dot(weights)
    return max_drawdown(port_ret_series)


def risk_contribution(weights: np.ndarray, cov_matrix: np.ndarray) -> np.ndarray:
    """
    Percentage Risk Contribution (PRC) for each asset.
    PRCᵢ = wᵢ · (Σw)ᵢ / σ²ₚ
    Values sum to 1.
    """
    port_variance     = np.dot(weights, np.dot(cov_matrix, weights))
    marginal_contrib  = np.dot(cov_matrix, weights)           # (Σw)
    contrib           = weights * marginal_contrib             # wᵢ · (Σw)ᵢ
    prc               = contrib / port_variance                # normalize
    return prc


# ═════════════════════════════════════════════════════════════════════════════
#  PORTFOLIO OPTIMIZATION
# ═════════════════════════════════════════════════════════════════════════════

def optimize_gmv(mean_returns: np.ndarray,
                 cov_matrix: np.ndarray,
                 n_assets: int):
    """
    Global Minimum Variance portfolio.
    Minimizes portfolio variance with no-short-selling constraints.
    Returns (weights, success_flag).
    """
    init_weights  = np.array([1 / n_assets] * n_assets)
    bounds        = tuple((0.0, 1.0) for _ in range(n_assets))
    constraints   = {"type": "eq", "fun": lambda w: np.sum(w) - 1}

    result = minimize(
        fun        = lambda w: portfolio_volatility(w, cov_matrix),
        x0         = init_weights,
        method     = "SLSQP",
        bounds     = bounds,
        constraints= constraints,
        options    = {"maxiter": 1000, "ftol": 1e-12},
    )
    return result.x, result.success


def optimize_tangency(mean_returns: np.ndarray,
                      cov_matrix: np.ndarray,
                      rf_annual: float,
                      n_assets: int):
    """
    Maximum Sharpe Ratio (Tangency) portfolio.
    Minimizes the negative Sharpe ratio with no-short-selling constraints.
    Returns (weights, success_flag).
    """
    init_weights = np.array([1 / n_assets] * n_assets)
    bounds       = tuple((0.0, 1.0) for _ in range(n_assets))
    constraints  = {"type": "eq", "fun": lambda w: np.sum(w) - 1}

    result = minimize(
        fun        = lambda w: -portfolio_sharpe(w, mean_returns, cov_matrix, rf_annual),
        x0         = init_weights,
        method     = "SLSQP",
        bounds     = bounds,
        constraints= constraints,
        options    = {"maxiter": 1000, "ftol": 1e-12},
    )
    return result.x, result.success


@st.cache_data(show_spinner=False)
def compute_efficient_frontier(mean_returns_tuple: tuple,
                               cov_matrix_tuple: tuple,
                               rf_annual: float,
                               n_assets: int,
                               n_points: int = 80):
    """
    Compute the efficient frontier by solving a constrained optimization at
    each target return level.  Returns lists of (volatility, return) pairs.
    NOTE: Uses tuples for cache-key compatibility (numpy arrays are not hashable).
    """
    mean_returns = np.array(mean_returns_tuple)
    cov_matrix   = np.array(cov_matrix_tuple)

    ann_mean_rets = mean_returns * TRADING_DAYS_PER_YEAR
    ret_min       = float(ann_mean_rets.min())
    ret_max       = float(ann_mean_rets.max())
    target_rets   = np.linspace(ret_min, ret_max, n_points)

    frontier_vols = []
    frontier_rets = []

    for target in target_rets:
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},
            {"type": "eq", "fun": lambda w, t=target: portfolio_return(w, mean_returns) - t},
        ]
        bounds = tuple((0.0, 1.0) for _ in range(n_assets))
        init   = np.array([1 / n_assets] * n_assets)
        res    = minimize(
            fun        = lambda w: portfolio_volatility(w, cov_matrix),
            x0         = init,
            method     = "SLSQP",
            bounds     = bounds,
            constraints= constraints,
            options    = {"maxiter": 500, "ftol": 1e-10},
        )
        if res.success:
            frontier_vols.append(portfolio_volatility(res.x, cov_matrix))
            frontier_rets.append(target)

    return frontier_vols, frontier_rets


# ═════════════════════════════════════════════════════════════════════════════
#  SUMMARY STATISTICS HELPER
# ═════════════════════════════════════════════════════════════════════════════

def build_summary_stats(returns_df: pd.DataFrame, rf_annual: float) -> pd.DataFrame:
    """
    Build a summary statistics table for all columns in returns_df.
    Columns: Ann. Return, Ann. Volatility, Sharpe, Sortino, Skewness,
             Kurtosis, Min Daily Return, Max Daily Return, Max Drawdown.
    """
    rows = {}
    for col in returns_df.columns:
        s = returns_df[col]
        rows[col] = {
            "Ann. Return":      f"{annualized_return(s):.2%}",
            "Ann. Volatility":  f"{annualized_volatility(s):.2%}",
            "Sharpe Ratio":     f"{sharpe_ratio(s, rf_annual):.2f}",
            "Sortino Ratio":    f"{sortino_ratio(s, rf_annual):.2f}",
            "Skewness":         f"{s.skew():.3f}",
            "Kurtosis":         f"{s.kurtosis():.3f}",
            "Min Daily Ret":    f"{s.min():.2%}",
            "Max Daily Ret":    f"{s.max():.2%}",
            "Max Drawdown":     f"{max_drawdown(s):.2%}",
        }
    return pd.DataFrame(rows).T


# ═════════════════════════════════════════════════════════════════════════════
#  STREAMLIT SIDEBAR — USER INPUTS
# ═════════════════════════════════════════════════════════════════════════════

st.sidebar.header("⚙️ Portfolio Settings")

# ── Ticker entry ──────────────────────────────────────────────────────────────
raw_ticker_input = st.sidebar.text_area(
    label       = f"Stock Tickers ({MIN_TICKERS}–{MAX_TICKERS}, comma-separated)",
    value       = "AAPL, MSFT, GOOGL, AMZN, JPM",
    height      = 80,
    help        = "Enter between 3 and 10 valid Yahoo Finance ticker symbols.",
)

# Parse tickers — strip whitespace, uppercase, remove blanks
user_tickers = [t.strip().upper() for t in raw_ticker_input.split(",") if t.strip()]
# Remove duplicates while preserving order
user_tickers = list(dict.fromkeys(user_tickers))

# ── Date range selection ──────────────────────────────────────────────────────
default_end   = date.today()
default_start = date(1990, 1, 1)   # default: 5-year window

start_date = st.sidebar.date_input("Start Date", value=default_start)
end_date   = st.sidebar.date_input("End Date",   value=default_end)

# ── Risk-free rate input ──────────────────────────────────────────────────────
rf_rate_pct = st.sidebar.number_input(
    label    = "Risk-Free Rate (% annualized)",
    min_value= 0.0,
    max_value= 20.0,
    value    = 2.0,
    step     = 0.1,
    help     = "Used in Sharpe and Sortino ratio calculations.",
)
rf_annual = rf_rate_pct / 100.0   # convert percentage → decimal

# ── Run button ────────────────────────────────────────────────────────────────
run_analysis = st.sidebar.button("▶ Run Analysis", type="primary", use_container_width=True)

# ── About / Methodology (sidebar expander) ────────────────────────────────────
with st.sidebar.expander("ℹ️ About & Methodology"):
    st.markdown("""
**Data Source:** Yahoo Finance via `yfinance` (adjusted closing prices).

**Returns:** Simple (arithmetic) daily returns — `pct_change()`.

**Annualization:** Mean return × 252; Volatility × √252.

**Sharpe Ratio:** (Ann. Return − Rf) / Ann. Volatility.

**Sortino Ratio:** (Ann. Return − Rf) / Downside Deviation (returns below daily Rf only).

**Max Drawdown:** Peak-to-trough decline in cumulative wealth index.

**Optimization:** `scipy.optimize.minimize` (SLSQP), no short-selling (weights ∈ [0,1], sum = 1).

**Portfolio Variance:** Full quadratic form wᵀΣw.

**Risk Contribution:** PRCᵢ = wᵢ(Σw)ᵢ / σ²ₚ (values sum to 1).

**Efficient Frontier:** Constrained optimization at each target return — NOT random simulation.

**Benchmark:** S&P 500 (^GSPC) — used for comparison only, never included in optimization.
    """)

# ═════════════════════════════════════════════════════════════════════════════
#  MAIN AREA — TITLE + TABS
# ═════════════════════════════════════════════════════════════════════════════

st.title("📈 Interactive Portfolio Analytics")
st.caption("FDA2 Project — Streamlit Community Cloud")

tab_explore, tab_risk, tab_corr, tab_portfolio, tab_sensitivity = st.tabs([
    "📊 Returns & Exploration",
    "⚠️ Risk Analysis",
    "🔗 Correlation & Covariance",
    "🏗️ Portfolio Construction",
    "🔍 Estimation Window Sensitivity",
])

# ── Guard: validate inputs BEFORE downloading ─────────────────────────────────
input_errors = []

if len(user_tickers) < MIN_TICKERS:
    input_errors.append(f"Please enter at least {MIN_TICKERS} ticker symbols.")
if len(user_tickers) > MAX_TICKERS:
    input_errors.append(f"Please enter no more than {MAX_TICKERS} ticker symbols.")

date_diff_years = (end_date - start_date).days / 365.25
if start_date >= end_date:
    input_errors.append("Start date must be before end date.")
elif date_diff_years < MIN_DATE_RANGE_YEARS:
    input_errors.append(f"Date range must be at least {MIN_DATE_RANGE_YEARS} years "
                        f"(selected: {date_diff_years:.1f} years).")

if not run_analysis:
    st.info("Configure your settings in the sidebar, then click **▶ Run Analysis**.")
    st.stop()

if input_errors:
    for err in input_errors:
        st.error(err)
    st.stop()

# ═════════════════════════════════════════════════════════════════════════════
#  DATA DOWNLOAD
# ═════════════════════════════════════════════════════════════════════════════

with st.spinner("Downloading price data from Yahoo Finance…"):
    prices_df, failed_tickers = download_prices(
        tickers = tuple(user_tickers),
        start   = start_date,
        end     = end_date,
    )

# Report any failed tickers
if failed_tickers:
    # Separate out the benchmark from user-entered tickers for clearer messaging
    failed_user  = [t for t in failed_tickers if t != BENCHMARK_TICKER]
    failed_bench = [t for t in failed_tickers if t == BENCHMARK_TICKER]
    if failed_user:
        st.warning(f"⚠️ The following ticker(s) could not be downloaded or had too much "
                   f"missing data and were removed: **{', '.join(failed_user)}**. "
                   "Check that the symbols are valid Yahoo Finance tickers.")
    if failed_bench:
        st.warning("⚠️ S&P 500 benchmark data could not be downloaded. "
                   "Benchmark comparisons will be unavailable.")

if prices_df.empty:
    st.error("No valid price data was retrieved. Please check your ticker symbols and try again.")
    st.stop()

# Separate stock prices from benchmark prices
stock_cols   = [c for c in prices_df.columns if c != BENCHMARK_TICKER]
has_benchmark= BENCHMARK_TICKER in prices_df.columns

# Enforce minimum tickers after failures
if len(stock_cols) < MIN_TICKERS:
    st.error(f"After removing invalid tickers, fewer than {MIN_TICKERS} stocks remain "
             f"({', '.join(stock_cols)}). Please add more valid tickers.")
    st.stop()

stock_prices = prices_df[stock_cols]                   # stock prices only
bench_prices = prices_df[[BENCHMARK_TICKER]] if has_benchmark else pd.DataFrame()

# Compute returns (simple arithmetic)
stock_returns = compute_simple_returns(stock_prices)   # shape: (T, N)
bench_returns = compute_simple_returns(bench_prices) if has_benchmark else pd.DataFrame()

# Combined returns (stocks + benchmark) for summary tables
all_returns = stock_returns.copy()
if has_benchmark:
    all_returns[BENCHMARK_TICKER] = bench_returns[BENCHMARK_TICKER]

# Basic portfolio inputs
n_assets       = len(stock_cols)                       # number of stocks
mean_daily_ret = stock_returns.mean().values            # shape: (N,)
cov_matrix     = stock_returns.cov().values             # shape: (N, N)
equal_weights  = np.array([1 / n_assets] * n_assets)   # 1/N weights

st.success(f"✅ Loaded **{len(stock_cols)} stocks** × "
           f"**{len(stock_returns)} trading days** "
           f"({start_date} → {end_date})")

# ═════════════════════════════════════════════════════════════════════════════
#  TAB 1 — RETURNS & EXPLORATION
# ═════════════════════════════════════════════════════════════════════════════

with tab_explore:
    st.header("Returns & Exploratory Analysis")

    # ── 1a. Summary statistics table ──────────────────────────────────────────
    st.subheader("Summary Statistics")
    st.caption("Annualized figures. Kurtosis is excess kurtosis (normal = 0).")
    summary_df = build_summary_stats(all_returns, rf_annual)
    st.dataframe(summary_df, use_container_width=True)

    st.divider()

    # ── 1b. Cumulative wealth index ($10,000 invested) ────────────────────────
    st.subheader("Cumulative Wealth Index — $10,000 Invested")

    # Multi-select to show/hide individual series
    default_visible = stock_cols + ([BENCHMARK_TICKER] if has_benchmark else [])
    visible_series  = st.multiselect(
        label   = "Show / Hide Series",
        options = default_visible,
        default = default_visible,
    )

    wealth_df = (1 + all_returns).cumprod() * 10_000   # cumulative wealth index

    fig_wealth = go.Figure()
    for col in visible_series:
        if col in wealth_df.columns:
            line_dash = "dash" if col == BENCHMARK_TICKER else "solid"
            fig_wealth.add_trace(go.Scatter(
                x    = wealth_df.index,
                y    = wealth_df[col],
                mode = "lines",
                name = col,
                line = dict(dash=line_dash, width=2),
            ))
    fig_wealth.update_layout(
        title     = "Growth of $10,000",
        xaxis_title = "Date",
        yaxis_title = "Portfolio Value (USD)",
        yaxis_tickprefix = "$",
        template  = "plotly_white",
        height    = 480,
        legend    = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_wealth, use_container_width=True)

    st.divider()

    # ── 1c. Distribution plot with histogram / Q-Q toggle ────────────────────
    st.subheader("Return Distribution")

    col_select, view_toggle = st.columns([2, 1])
    dist_ticker = col_select.selectbox("Select Stock", options=stock_cols, key="dist_ticker")
    dist_view   = view_toggle.radio("View", options=["Histogram", "Q-Q Plot"], horizontal=True)

    dist_returns = stock_returns[dist_ticker].dropna()

    if dist_view == "Histogram":
        # Histogram + fitted normal curve
        mu_dist    = float(dist_returns.mean())
        sig_dist   = float(dist_returns.std())
        x_range    = np.linspace(dist_returns.min(), dist_returns.max(), 300)
        normal_pdf = stats.norm.pdf(x_range, mu_dist, sig_dist)

        fig_dist = go.Figure()
        fig_dist.add_trace(go.Histogram(
            x           = dist_returns,
            nbinsx      = 80,
            histnorm    = "probability density",
            name        = "Daily Returns",
            marker_color= "steelblue",
            opacity     = 0.7,
        ))
        fig_dist.add_trace(go.Scatter(
            x    = x_range,
            y    = normal_pdf,
            mode = "lines",
            name = "Fitted Normal",
            line = dict(color="red", width=2.5),
        ))
        fig_dist.update_layout(
            title       = f"{dist_ticker} — Daily Return Distribution",
            xaxis_title = "Daily Return",
            yaxis_title = "Density",
            xaxis_tickformat = ".1%",
            template    = "plotly_white",
            height      = 420,
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    else:
        # Q-Q plot — reveals fat tails more clearly than a histogram
        (osm, osr), (slope, intercept, _) = stats.probplot(dist_returns)
        qq_line_x = np.array([min(osm), max(osm)])
        qq_line_y = slope * qq_line_x + intercept

        fig_qq = go.Figure()
        fig_qq.add_trace(go.Scatter(
            x    = osm,
            y    = osr,
            mode = "markers",
            name = "Sample Quantiles",
            marker= dict(color="steelblue", size=4, opacity=0.6),
        ))
        fig_qq.add_trace(go.Scatter(
            x    = qq_line_x,
            y    = qq_line_y,
            mode = "lines",
            name = "Normal Reference Line",
            line = dict(color="red", width=2, dash="dash"),
        ))
        fig_qq.update_layout(
            title       = f"{dist_ticker} — Q-Q Plot (vs. Normal Distribution)",
            xaxis_title = "Theoretical Quantiles",
            yaxis_title = "Sample Quantiles",
            template    = "plotly_white",
            height      = 420,
        )
        st.plotly_chart(fig_qq, use_container_width=True)
        st.caption("Points deviating from the red line indicate non-normality. "
                   "An S-curve or heavy tails (points above/below the line at the extremes) "
                   "are typical for financial return data.")


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 2 — RISK ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════

with tab_risk:
    st.header("Risk Analysis")

    # ── 2a. Rolling volatility ─────────────────────────────────────────────────
    st.subheader("Rolling Annualized Volatility")

    vol_window = st.select_slider(
        label   = "Rolling Window (days)",
        options = [30, 60, 90, 120],
        value   = 60,
        key     = "vol_window",
    )

    fig_roll_vol = go.Figure()
    for col in stock_cols:
        rolling_vol_series = (
            stock_returns[col]
            .rolling(window=vol_window)
            .std() * math.sqrt(TRADING_DAYS_PER_YEAR)
        )
        fig_roll_vol.add_trace(go.Scatter(
            x    = rolling_vol_series.index,
            y    = rolling_vol_series,
            mode = "lines",
            name = col,
            line = dict(width=1.8),
        ))
    fig_roll_vol.update_layout(
        title        = f"{vol_window}-Day Rolling Annualized Volatility",
        xaxis_title  = "Date",
        yaxis_title  = "Annualized Volatility",
        yaxis_tickformat = ".0%",
        template     = "plotly_white",
        height       = 440,
        legend       = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_roll_vol, use_container_width=True)
    st.caption(f"First {vol_window - 1} observations are NaN (expected — insufficient window history).")

    st.divider()

    # ── 2b. Drawdown analysis ──────────────────────────────────────────────────
    st.subheader("Drawdown Analysis")

    dd_ticker = st.selectbox("Select Stock", options=stock_cols, key="dd_ticker")
    dd_series = drawdown_series(stock_returns[dd_ticker])
    mdd_value = max_drawdown(stock_returns[dd_ticker])

    st.metric(
        label = f"Maximum Drawdown — {dd_ticker}",
        value = f"{mdd_value:.2%}",
    )

    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(
        x    = dd_series.index,
        y    = dd_series,
        mode = "lines",
        fill = "tozeroy",
        name = "Drawdown",
        line = dict(color="crimson", width=1.5),
        fillcolor= "rgba(220,20,60,0.15)",
    ))
    fig_dd.update_layout(
        title        = f"{dd_ticker} — Percentage Drawdown from Running Peak",
        xaxis_title  = "Date",
        yaxis_title  = "Drawdown",
        yaxis_tickformat = ".0%",
        template     = "plotly_white",
        height       = 400,
    )
    st.plotly_chart(fig_dd, use_container_width=True)

    st.divider()

    # ── 2c. Risk-adjusted metrics table ───────────────────────────────────────
    st.subheader("Risk-Adjusted Metrics")
    st.caption(f"Risk-free rate: **{rf_rate_pct:.1f}%** annualized")

    risk_rows = {}
    for col in all_returns.columns:
        s = all_returns[col]
        risk_rows[col] = {
            "Ann. Return":     f"{annualized_return(s):.2%}",
            "Ann. Volatility": f"{annualized_volatility(s):.2%}",
            "Sharpe Ratio":    f"{sharpe_ratio(s, rf_annual):.3f}",
            "Sortino Ratio":   f"{sortino_ratio(s, rf_annual):.3f}",
            "Max Drawdown":    f"{max_drawdown(s):.2%}",
        }
    risk_df = pd.DataFrame(risk_rows).T
    st.dataframe(risk_df, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 3 — CORRELATION & COVARIANCE
# ═════════════════════════════════════════════════════════════════════════════

with tab_corr:
    st.header("Correlation & Covariance Analysis")

    # ── 3a. Correlation heatmap ────────────────────────────────────────────────
    st.subheader("Pairwise Correlation Matrix")

    corr_matrix = stock_returns.corr()

    fig_corr = go.Figure(go.Heatmap(
        z           = corr_matrix.values,
        x           = corr_matrix.columns.tolist(),
        y           = corr_matrix.index.tolist(),
        colorscale  = "RdBu",   # diverging, centered at 0
        zmid        = 0,
        zmin        = -1,
        zmax        = 1,
        text        = np.round(corr_matrix.values, 2),
        texttemplate= "%{text}",
        textfont    = dict(size=12),
        showscale   = True,
        colorbar    = dict(title="Correlation"),
    ))
    fig_corr.update_layout(
        title    = "Daily Return Correlation Matrix",
        template = "plotly_white",
        height   = 500,
        xaxis    = dict(title=""),
        yaxis    = dict(title="", autorange="reversed"),
    )
    st.plotly_chart(fig_corr, use_container_width=True)

    st.divider()

    # ── 3b. Rolling correlation ────────────────────────────────────────────────
    st.subheader("Rolling Pairwise Correlation")

    rc_col1, rc_col2 = st.columns(2)
    ticker_a  = rc_col1.selectbox("Stock A", options=stock_cols, index=0, key="rc_a")
    ticker_b  = rc_col2.selectbox("Stock B", options=stock_cols,
                                  index=min(1, len(stock_cols) - 1), key="rc_b")
    rc_window = st.slider("Rolling Window (days)", min_value=20, max_value=252,
                          value=60, step=10, key="rc_window")

    if ticker_a == ticker_b:
        st.warning("Please select two different stocks to compute rolling correlation.")
    else:
        rolling_corr_series = (
            stock_returns[ticker_a]
            .rolling(window=rc_window)
            .corr(stock_returns[ticker_b])
        )
        fig_rc = go.Figure()
        fig_rc.add_trace(go.Scatter(
            x    = rolling_corr_series.index,
            y    = rolling_corr_series,
            mode = "lines",
            name = f"{ticker_a} vs {ticker_b}",
            line = dict(color="darkorange", width=1.8),
        ))
        fig_rc.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
        fig_rc.update_layout(
            title        = f"{rc_window}-Day Rolling Correlation: {ticker_a} vs {ticker_b}",
            xaxis_title  = "Date",
            yaxis_title  = "Correlation",
            yaxis_range  = [-1, 1],
            template     = "plotly_white",
            height       = 400,
        )
        st.plotly_chart(fig_rc, use_container_width=True)

    st.divider()

    # ── 3c. Covariance matrix (behind expander) ────────────────────────────────
    with st.expander("📋 Covariance Matrix (daily returns)"):
        cov_df = stock_returns.cov()
        st.caption("Values are daily covariances. Multiply by 252 for annualized covariance.")
        st.dataframe(cov_df.style.format("{:.6f}"), use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 4 — PORTFOLIO CONSTRUCTION & OPTIMIZATION
# ═════════════════════════════════════════════════════════════════════════════

with tab_portfolio:
    st.header("Portfolio Construction & Optimization")

    # ── Optimize GMV and Tangency ─────────────────────────────────────────────
    with st.spinner("Running portfolio optimization…"):
        gmv_weights,  gmv_success  = optimize_gmv(mean_daily_ret, cov_matrix, n_assets)
        tang_weights, tang_success = optimize_tangency(mean_daily_ret, cov_matrix,
                                                       rf_annual, n_assets)

    if not gmv_success:
        st.warning("⚠️ GMV optimization did not fully converge. Results may be approximate.")
    if not tang_success:
        st.warning("⚠️ Tangency optimization did not fully converge. Results may be approximate.")

    # ── Efficient Frontier (cached) ───────────────────────────────────────────
    with st.spinner("Computing efficient frontier…"):
        ef_vols, ef_rets = compute_efficient_frontier(
            mean_returns_tuple = tuple(mean_daily_ret),
            cov_matrix_tuple   = tuple(map(tuple, cov_matrix)),
            rf_annual          = rf_annual,
            n_assets           = n_assets,
        )

    # ── 4a. Custom Portfolio sliders ──────────────────────────────────────────
    st.subheader("🎛️ Custom Portfolio Builder")
    st.caption("Adjust the sliders to set your desired allocation. "
               "Weights are automatically normalized to sum to 100%.")

    raw_slider_weights = []
    slider_cols        = st.columns(min(n_assets, 5))   # up to 5 columns per row

    for i, ticker_name in enumerate(stock_cols):
        col_idx         = i % len(slider_cols)
        default_val     = round(100 / n_assets, 1)
        raw_w           = slider_cols[col_idx].slider(
            label    = ticker_name,
            min_value= 0.0,
            max_value= 100.0,
            value    = default_val,
            step     = 0.5,
            key      = f"custom_w_{ticker_name}",
        )
        raw_slider_weights.append(raw_w)

    # Normalize custom weights so they sum to 1
    raw_weight_sum = sum(raw_slider_weights)
    if raw_weight_sum == 0:
        st.error("All custom weights are zero — please adjust at least one slider.")
        custom_weights = equal_weights.copy()
    else:
        custom_weights = np.array(raw_slider_weights) / raw_weight_sum

    # Display normalized weights
    st.markdown("**Normalized Custom Weights:**")
    norm_weight_df = pd.DataFrame({
        "Ticker": stock_cols,
        "Weight": [f"{w:.2%}" for w in custom_weights],
    }).set_index("Ticker").T
    st.dataframe(norm_weight_df, use_container_width=True)

    st.divider()

    # ── Helper: metrics dict for a portfolio ──────────────────────────────────
    def portfolio_metrics_dict(weights, label):
        port_series = stock_returns.dot(weights)
        return {
            "Portfolio":       label,
            "Ann. Return":     f"{portfolio_return(weights, mean_daily_ret):.2%}",
            "Ann. Volatility": f"{portfolio_volatility(weights, cov_matrix):.2%}",
            "Sharpe Ratio":    f"{portfolio_sharpe(weights, mean_daily_ret, cov_matrix, rf_annual):.3f}",
            "Sortino Ratio":   f"{portfolio_sortino(weights, stock_returns, rf_annual):.3f}",
            "Max Drawdown":    f"{portfolio_max_drawdown(weights, stock_returns):.2%}",
        }

    # ── 4b. Portfolio summary cards ───────────────────────────────────────────
    st.subheader("Portfolio Summary")

    port_names   = ["Equal Weight (1/N)", "GMV", "Tangency", "Custom"]
    port_weights = [equal_weights, gmv_weights, tang_weights, custom_weights]

    card_cols = st.columns(4)
    for idx, (pname, pwt) in enumerate(zip(port_names, port_weights)):
        p_ret  = portfolio_return(pwt, mean_daily_ret)
        p_vol  = portfolio_volatility(pwt, cov_matrix)
        p_shr  = portfolio_sharpe(pwt, mean_daily_ret, cov_matrix, rf_annual)
        p_srt  = portfolio_sortino(pwt, stock_returns, rf_annual)
        p_mdd  = portfolio_max_drawdown(pwt, stock_returns)
        with card_cols[idx]:
            st.markdown(f"**{pname}**")
            st.metric("Ann. Return",    f"{p_ret:.2%}")
            st.metric("Ann. Volatility",f"{p_vol:.2%}")
            st.metric("Sharpe Ratio",   f"{p_shr:.3f}")
            st.metric("Sortino Ratio",  f"{p_srt:.3f}")
            st.metric("Max Drawdown",   f"{p_mdd:.2%}")

    st.divider()

    # ── 4c. Portfolio weights charts ──────────────────────────────────────────
    st.subheader("Portfolio Weights")

    w_tab1, w_tab2, w_tab3 = st.tabs(["GMV Weights", "Tangency Weights", "Custom Weights"])

    def weights_bar_chart(weights, title):
        fig = go.Figure(go.Bar(
            x           = stock_cols,
            y           = weights,
            text        = [f"{w:.1%}" for w in weights],
            textposition= "outside",
            marker_color= "steelblue",
        ))
        fig.update_layout(
            title        = title,
            xaxis_title  = "Ticker",
            yaxis_title  = "Weight",
            yaxis_tickformat = ".0%",
            yaxis_range  = [0, max(max(weights) * 1.25, 0.1)],
            template     = "plotly_white",
            height       = 380,
        )
        return fig

    with w_tab1:
        st.plotly_chart(weights_bar_chart(gmv_weights, "Global Minimum Variance — Weights"),
                        use_container_width=True)
    with w_tab2:
        st.plotly_chart(weights_bar_chart(tang_weights, "Tangency (Max Sharpe) — Weights"),
                        use_container_width=True)
    with w_tab3:
        st.plotly_chart(weights_bar_chart(custom_weights, "Custom Portfolio — Normalized Weights"),
                        use_container_width=True)

    st.divider()

    # ── 4d. Risk Contribution ──────────────────────────────────────────────────
    st.subheader("Risk Contribution Decomposition")
    st.info(
        "**What is Risk Contribution?** "
        "The Percentage Risk Contribution (PRC) for each asset shows what fraction "
        "of total portfolio variance it contributes — *accounting for correlations*. "
        "A stock with **10% weight but 25% risk contribution** is a disproportionate "
        "source of portfolio volatility. PRC values sum to 100%."
    )

    prc_gmv  = risk_contribution(gmv_weights,  cov_matrix)
    prc_tang = risk_contribution(tang_weights, cov_matrix)

    prc_col1, prc_col2 = st.columns(2)

    def prc_bar(prc_vals, port_weights_vals, title):
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name        = "Weight",
            x           = stock_cols,
            y           = port_weights_vals,
            text        = [f"{w:.1%}" for w in port_weights_vals],
            textposition= "outside",
            marker_color= "steelblue",
            offsetgroup = 0,
        ))
        fig.add_trace(go.Bar(
            name        = "Risk Contribution",
            x           = stock_cols,
            y           = prc_vals,
            text        = [f"{p:.1%}" for p in prc_vals],
            textposition= "outside",
            marker_color= "crimson",
            offsetgroup = 1,
        ))
        fig.update_layout(
            title        = title,
            xaxis_title  = "Ticker",
            yaxis_title  = "Fraction",
            yaxis_tickformat = ".0%",
            barmode      = "group",
            template     = "plotly_white",
            height       = 420,
            legend       = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        return fig

    with prc_col1:
        st.plotly_chart(prc_bar(prc_gmv, gmv_weights, "GMV — Weight vs Risk Contribution"),
                        use_container_width=True)
    with prc_col2:
        st.plotly_chart(prc_bar(prc_tang, tang_weights, "Tangency — Weight vs Risk Contribution"),
                        use_container_width=True)

    st.divider()

    # ── 4e. Efficient Frontier + CAL ──────────────────────────────────────────
    st.subheader("Efficient Frontier & Capital Allocation Line")
    st.info(
        "**Efficient Frontier:** Each point represents a portfolio with the lowest possible "
        "volatility for a given expected return (no short-selling). Portfolios *below* the "
        "frontier are sub-optimal. "
        "**Capital Allocation Line (CAL):** The line from the risk-free rate through the "
        "Tangency (Maximum Sharpe) portfolio. Points on the CAL represent combinations of "
        "the risk-free asset and the tangency portfolio — they dominate all other portfolios "
        "for investors who can lend/borrow at the risk-free rate."
    )

    fig_ef = go.Figure()

    # Frontier curve
    if ef_vols:
        fig_ef.add_trace(go.Scatter(
            x    = ef_vols,
            y    = ef_rets,
            mode = "lines",
            name = "Efficient Frontier",
            line = dict(color="navy", width=2.5),
        ))

    # Capital Allocation Line
    if ef_vols:
        tang_vol = portfolio_volatility(tang_weights, cov_matrix)
        tang_ret = portfolio_return(tang_weights, mean_daily_ret)
        cal_x    = [0, max(ef_vols) * 1.2]
        slope_cal= (tang_ret - rf_annual) / tang_vol if tang_vol > 0 else 0
        cal_y    = [rf_annual, rf_annual + slope_cal * cal_x[1]]
        fig_ef.add_trace(go.Scatter(
            x    = cal_x,
            y    = cal_y,
            mode = "lines",
            name = "Capital Allocation Line (CAL)",
            line = dict(color="green", width=1.8, dash="dash"),
        ))

    # Individual stocks
    for col in stock_cols:
        s_vol = annualized_volatility(stock_returns[col])
        s_ret = annualized_return(stock_returns[col])
        fig_ef.add_trace(go.Scatter(
            x      = [s_vol],
            y      = [s_ret],
            mode   = "markers+text",
            name   = col,
            text   = [col],
            textposition = "top center",
            marker = dict(size=9, symbol="circle"),
        ))

    # Benchmark
    if has_benchmark:
        b_vol = annualized_volatility(bench_returns[BENCHMARK_TICKER])
        b_ret = annualized_return(bench_returns[BENCHMARK_TICKER])
        fig_ef.add_trace(go.Scatter(
            x      = [b_vol],
            y      = [b_ret],
            mode   = "markers+text",
            name   = "S&P 500",
            text   = ["S&P 500"],
            textposition = "top center",
            marker = dict(size=11, symbol="diamond", color="black"),
        ))

    # Portfolio special points
    special_portfolios = {
        "Equal Weight": (portfolio_volatility(equal_weights, cov_matrix),
                         portfolio_return(equal_weights, mean_daily_ret), "square", "darkorange"),
        "GMV":          (portfolio_volatility(gmv_weights,  cov_matrix),
                         portfolio_return(gmv_weights,  mean_daily_ret), "star",   "gold"),
        "Tangency":     (portfolio_volatility(tang_weights, cov_matrix),
                         portfolio_return(tang_weights, mean_daily_ret), "star",   "green"),
        "Custom":       (portfolio_volatility(custom_weights, cov_matrix),
                         portfolio_return(custom_weights, mean_daily_ret), "x",    "purple"),
    }
    for sp_name, (sp_vol, sp_ret, sp_sym, sp_color) in special_portfolios.items():
        fig_ef.add_trace(go.Scatter(
            x      = [sp_vol],
            y      = [sp_ret],
            mode   = "markers+text",
            name   = sp_name,
            text   = [sp_name],
            textposition = "top center",
            marker = dict(size=14, symbol=sp_sym, color=sp_color,
                          line=dict(width=1.5, color="white")),
        ))

    fig_ef.update_layout(
        title        = "Efficient Frontier, Individual Stocks & Capital Allocation Line",
        xaxis_title  = "Annualized Volatility (σ)",
        yaxis_title  = "Annualized Expected Return",
        xaxis_tickformat = ".1%",
        yaxis_tickformat = ".1%",
        template     = "plotly_white",
        height       = 560,
        legend       = dict(orientation="v", x=1.02, y=1),
    )
    st.plotly_chart(fig_ef, use_container_width=True)

    st.divider()

    # ── 4f. Portfolio comparison — cumulative wealth ───────────────────────────
    st.subheader("Portfolio Comparison — Cumulative Wealth ($10,000)")

    comp_series = {}
    comp_series["Equal Weight"] = stock_returns.dot(equal_weights)
    comp_series["GMV"]          = stock_returns.dot(gmv_weights)
    comp_series["Tangency"]     = stock_returns.dot(tang_weights)
    comp_series["Custom"]       = stock_returns.dot(custom_weights)
    if has_benchmark:
        comp_series["S&P 500"]  = bench_returns[BENCHMARK_TICKER]

    fig_comp = go.Figure()
    dash_styles = {"S&P 500": "dash"}
    for pname, pser in comp_series.items():
        cum_wealth = (1 + pser).cumprod() * 10_000
        fig_comp.add_trace(go.Scatter(
            x    = cum_wealth.index,
            y    = cum_wealth,
            mode = "lines",
            name = pname,
            line = dict(width=2, dash=dash_styles.get(pname, "solid")),
        ))
    fig_comp.update_layout(
        title        = "Cumulative Wealth Index — Portfolio Comparison",
        xaxis_title  = "Date",
        yaxis_title  = "Portfolio Value (USD)",
        yaxis_tickprefix = "$",
        template     = "plotly_white",
        height       = 460,
        legend       = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_comp, use_container_width=True)

    # ── 4g. Portfolio comparison — summary table ──────────────────────────────
    st.subheader("Portfolio Comparison Table")

    all_port_rows = []
    for pname, pwt in zip(port_names, port_weights):
        all_port_rows.append(portfolio_metrics_dict(pwt, pname))
    if has_benchmark:
        b_ret_s = bench_returns[BENCHMARK_TICKER]
        all_port_rows.append({
            "Portfolio":       "S&P 500 Benchmark",
            "Ann. Return":     f"{annualized_return(b_ret_s):.2%}",
            "Ann. Volatility": f"{annualized_volatility(b_ret_s):.2%}",
            "Sharpe Ratio":    f"{sharpe_ratio(b_ret_s, rf_annual):.3f}",
            "Sortino Ratio":   f"{sortino_ratio(b_ret_s, rf_annual):.3f}",
            "Max Drawdown":    f"{max_drawdown(b_ret_s):.2%}",
        })

    comp_table_df = pd.DataFrame(all_port_rows).set_index("Portfolio")
    st.dataframe(comp_table_df, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 5 — ESTIMATION WINDOW SENSITIVITY
# ═════════════════════════════════════════════════════════════════════════════

with tab_sensitivity:
    st.header("Estimation Window Sensitivity Analysis")

    st.info(
        "**Why does this matter?** Mean-variance optimization is highly sensitive to its "
        "inputs — small changes in estimated returns or covariances can produce very "
        "different portfolio weights. This section lets you compare GMV and Tangency "
        "portfolios estimated over different lookback windows using the *same* full price "
        "history. Historical optimization results are only as stable as the inputs that "
        "produced them."
    )

    # ── Determine available lookback options based on date range ───────────────
    available_years = int(date_diff_years)   # e.g. 7 → can offer 1, 3, 5, full

    lookback_options = {}                    # label → number of trading days
    for yrs in [1, 3, 5]:
        if available_years >= yrs:
            lookback_options[f"Trailing {yrs} Year{'s' if yrs > 1 else ''}"] = yrs * TRADING_DAYS_PER_YEAR
    lookback_options["Full Sample"] = len(stock_returns)

    selected_windows = st.multiselect(
        "Select Lookback Windows to Compare",
        options  = list(lookback_options.keys()),
        default  = list(lookback_options.keys()),
        key      = "sens_windows",
    )

    if not selected_windows:
        st.warning("Please select at least one lookback window.")
    else:
        gmv_rows  = []    # rows for GMV comparison table
        tang_rows = []    # rows for Tangency comparison table

        # Weight DataFrames for grouped bar chart
        gmv_weight_records  = {}
        tang_weight_records = {}

        for window_label in selected_windows:
            n_days = lookback_options[window_label]
            # Use the most recent n_days rows
            ret_window = stock_returns.iloc[-int(n_days):]

            if len(ret_window) < 30:
                st.warning(f"Window '{window_label}' has insufficient data (<30 days). Skipping.")
                continue

            mu_w   = ret_window.mean().values
            cov_w  = ret_window.cov().values

            # Optimize GMV
            gmv_w, gmv_ok   = optimize_gmv(mu_w, cov_w, n_assets)
            # Optimize Tangency
            tang_w, tang_ok = optimize_tangency(mu_w, cov_w, rf_annual, n_assets)

            # GMV row
            gmv_row = {"Window": window_label}
            for i, t in enumerate(stock_cols):
                gmv_row[t] = f"{gmv_w[i]:.1%}"
            gmv_row["Ann. Return"]     = f"{portfolio_return(gmv_w, mu_w):.2%}"
            gmv_row["Ann. Volatility"] = f"{portfolio_volatility(gmv_w, cov_w):.2%}"
            gmv_rows.append(gmv_row)
            gmv_weight_records[window_label] = gmv_w

            # Tangency row
            tang_row = {"Window": window_label}
            for i, t in enumerate(stock_cols):
                tang_row[t] = f"{tang_w[i]:.1%}"
            tang_row["Ann. Return"]     = f"{portfolio_return(tang_w, mu_w):.2%}"
            tang_row["Ann. Volatility"] = f"{portfolio_volatility(tang_w, cov_w):.2%}"
            tang_row["Sharpe Ratio"]    = f"{portfolio_sharpe(tang_w, mu_w, cov_w, rf_annual):.3f}"
            tang_rows.append(tang_row)
            tang_weight_records[window_label] = tang_w

        # ── Tables ────────────────────────────────────────────────────────────
        st.subheader("GMV Portfolio — Weights & Metrics by Lookback Window")
        if gmv_rows:
            st.dataframe(pd.DataFrame(gmv_rows).set_index("Window"), use_container_width=True)

        st.subheader("Tangency Portfolio — Weights & Metrics by Lookback Window")
        if tang_rows:
            st.dataframe(pd.DataFrame(tang_rows).set_index("Window"), use_container_width=True)

        st.divider()

        # ── Grouped bar chart of weights across windows ───────────────────────
        if len(gmv_weight_records) > 1:
            st.subheader("GMV Weights Across Lookback Windows")

            fig_sens_gmv = go.Figure()
            for ticker_i, tkr_name in enumerate(stock_cols):
                fig_sens_gmv.add_trace(go.Bar(
                    name = tkr_name,
                    x    = list(gmv_weight_records.keys()),
                    y    = [gmv_weight_records[wl][ticker_i]
                            for wl in gmv_weight_records],
                    text = [f"{gmv_weight_records[wl][ticker_i]:.1%}"
                            for wl in gmv_weight_records],
                    textposition = "outside",
                ))
            fig_sens_gmv.update_layout(
                title        = "GMV Portfolio Weights by Estimation Window",
                xaxis_title  = "Lookback Window",
                yaxis_title  = "Weight",
                yaxis_tickformat = ".0%",
                barmode      = "group",
                template     = "plotly_white",
                height       = 440,
                legend       = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_sens_gmv, use_container_width=True)

            st.subheader("Tangency Weights Across Lookback Windows")

            fig_sens_tang = go.Figure()
            for ticker_i, tkr_name in enumerate(stock_cols):
                fig_sens_tang.add_trace(go.Bar(
                    name = tkr_name,
                    x    = list(tang_weight_records.keys()),
                    y    = [tang_weight_records[wl][ticker_i]
                            for wl in tang_weight_records],
                    text = [f"{tang_weight_records[wl][ticker_i]:.1%}"
                            for wl in tang_weight_records],
                    textposition = "outside",
                ))
            fig_sens_tang.update_layout(
                title        = "Tangency Portfolio Weights by Estimation Window",
                xaxis_title  = "Lookback Window",
                yaxis_title  = "Weight",
                yaxis_tickformat = ".0%",
                barmode      = "group",
                template     = "plotly_white",
                height       = 440,
                legend       = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_sens_tang, use_container_width=True)
