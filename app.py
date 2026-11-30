"""
Risk-Managed Momentum – interactive backtest (Streamlit app)
2270 Financial Modeling – Group Assignment

This app mirrors the methodology of the group's final notebook
(Group_S_Momentum_Strategy_Final.ipynb):

  MOM  : plain momentum, weight 1 on WML (= Hi PRIOR - Lo PRIOR)
  CVOL : constant-volatility momentum, w = sigma_target / sigma_hat (Barroso & Santa-Clara, 2015)
  CI   : crash-indicator momentum, same scaling as CVOL but the sign is reversed
         when the (lagged) crash indicator is on (simplified Dierkes & Krupski, 2022)

All signals for month t use data up to the end of month t-1 (shift(1)).
Investor total return = RF + w * WML. Costs are one-way bps on all notional traded,
counting both legs (long and short).

Data: Kenneth R. French Data Library, downloaded at run time (no local data files).
Run locally with:  streamlit run app.py
"""

import io
import re
import zipfile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="Risk-Managed Momentum", page_icon="📈", layout="wide")

# =====================================================================================
# 1. Data: Kenneth R. French Data Library
# =====================================================================================
BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "mom_m": "10_Portfolios_Prior_12_2_CSV.zip",
    "mom_d": "10_Portfolios_Prior_12_2_Daily_CSV.zip",
    "ff_m": "F-F_Research_Data_Factors_CSV.zip",
    "ff_d": "F-F_Research_Data_Factors_daily_CSV.zip",
}
PDR_NAMES = {
    "mom_m": "10_Portfolios_Prior_12_2",
    "mom_d": "10_Portfolios_Prior_12_2_Daily",
    "ff_m": "F-F_Research_Data_Factors",
    "ff_d": "F-F_Research_Data_Factors_daily",
}


def fetch_french(fname, block=0, pct=True):
    """Download a French-library zip and return one data block as a DataFrame (in decimals)."""
    r = requests.get(BASE_URL + fname, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        text = z.read(z.namelist()[0]).decode("latin-1")
    lines = text.splitlines()
    row = re.compile(r"^\s*(\d{6}|\d{8})\s*,")
    blocks, i = [], 0
    while i < len(lines):
        if row.match(lines[i]) and i > 0 and "," in lines[i - 1] and not row.match(lines[i - 1]):
            header = [h.strip() for h in lines[i - 1].split(",")][1:]
            data = []
            while i < len(lines) and row.match(lines[i]):
                data.append([x.strip() for x in lines[i].split(",")])
                i += 1
            blocks.append((header, data))
        else:
            i += 1
    header, data = blocks[block]
    idx = [d[0] for d in data]
    df = pd.DataFrame([d[1:len(header) + 1] for d in data], columns=header, dtype=float)
    df = df.mask(df <= -99.99)
    if pct:
        df = df / 100.0
    if len(idx[0]) == 6:
        df.index = pd.PeriodIndex([f"{s[:4]}-{s[4:]}" for s in idx], freq="M")
    else:
        df.index = pd.to_datetime(idx, format="%Y%m%d")
    return df


def load_one(key, block=0):
    """Primary route: pandas-datareader (famafrench). Fallback: direct HTTP download of the same file."""
    daily = key.endswith("_d")
    try:
        import pandas_datareader.data as web

        df = web.DataReader(PDR_NAMES[key], "famafrench", start="1926-01-01")[block].copy()
        df.columns = [str(c).strip() for c in df.columns]
        df = df.mask(df <= -99.99) / 100.0
        if daily:
            df.index = pd.to_datetime(df.index.to_timestamp() if isinstance(df.index, pd.PeriodIndex) else df.index)
        elif not isinstance(df.index, pd.PeriodIndex):
            df.index = pd.to_datetime(df.index).to_period("M")
        first_ok = df.index[0] <= (pd.Timestamp("1927-01-31") if daily else pd.Period("1927-01", "M"))
        cols_ok = {"Lo PRIOR", "Hi PRIOR"} <= set(df.columns) or {"Mkt-RF", "RF"} <= set(df.columns)
        if not (first_ok and cols_ok):
            raise ValueError("unexpected format")
        source = "pandas-datareader (famafrench API)"
    except Exception as err:
        df = fetch_french(FILES[key], block)
        source = f"direct HTTP download (pandas-datareader unavailable: {type(err).__name__})"
    return df, source


@st.cache_data(ttl=24 * 3600, show_spinner="Downloading data from the Kenneth R. French Data Library…")
def load_data(weighting):
    """Download all four datasets once and cache them for 24 hours."""
    blk = 0 if weighting == "Value-weighted" else 1
    mom_m, s1 = load_one("mom_m", blk)
    mom_d, s2 = load_one("mom_d", blk)
    ff_m, s3 = load_one("ff_m", 0)
    ff_d, s4 = load_one("ff_d", 0)
    sources = {"Momentum deciles, monthly": s1, "Momentum deciles, daily": s2,
               "FF3 factors, monthly": s3, "FF3 factors, daily": s4}
    return mom_m, mom_d, ff_m, ff_d, sources


# =====================================================================================
# 2. Strategy functions (same as the notebook, with parameters passed in)
# =====================================================================================
def build_signals(wml_d, wml_m, mkt_m, mkt_ex_d, vol_window, beta_window, bear_months):
    """All signals for month t, computed from data up to the end of month t-1."""
    mkt_ex = mkt_ex_d.reindex(wml_d.index)
    var_d = (wml_d ** 2).rolling(vol_window).sum() * 21 / vol_window          # monthly variance forecast
    beta_d = wml_d.rolling(beta_window).cov(mkt_ex) / mkt_ex.rolling(beta_window).var()

    def month_end(s):
        return s.groupby(s.index.to_period("M")).last()

    sigma_ann = np.sqrt(month_end(var_d) * 12)                                 # annualised sigma_hat
    beta_mom = month_end(beta_d)
    mkt_2y = (1 + mkt_m).rolling(bear_months).apply(np.prod, raw=True) - 1
    bear = mkt_2y < 0
    rebound = bear & (mkt_m > 0)
    crash = rebound & (beta_mom.reindex(mkt_m.index) < 0)
    sig = pd.DataFrame({                                                        # shift(1): known at end of t-1
        "sigma_hat": sigma_ann.shift(1), "beta_mom": beta_mom.shift(1), "mkt_2y": mkt_2y.shift(1),
        "bear": bear.shift(1), "rebound": rebound.shift(1), "crash": crash.shift(1),
    }).reindex(wml_m.index)
    sig[["bear", "rebound", "crash"]] = (
        sig[["bear", "rebound", "crash"]].astype("boolean").fillna(False).astype(bool)
    )
    return sig


def make_weights(sig, idx, sigma_target, cap, use_crash):
    scale = sigma_target / sig.loc[idx, "sigma_hat"]
    if cap is not None:
        scale = scale.clip(upper=cap)
    crash = sig.loc[idx, "crash"] if use_crash else pd.Series(False, index=idx)
    return pd.DataFrame({"MOM": 1.0, "CVOL": scale, "CI": np.where(crash, -scale, scale)}, index=idx)


def turnover(w, replacement):
    """Notional traded per month per unit of capital, counting BOTH legs (long and short).
    Within a leg, positions kept from last month are re-sorted (share `replacement` sold and re-bought);
    changes in exposure and sign flips are traded in full."""
    prev = w.shift(1).fillna(0.0)
    same_side = np.sign(w) == np.sign(prev)
    kept = pd.Series(np.where(same_side, np.minimum(w.abs(), prev.abs()), 0.0), index=w.index)
    one_leg = w.abs() + prev.abs() - 2 * kept * (1 - replacement)
    return 2 * one_leg


def backtest(W, wml_m, rf_m, tc_bps, replacement):
    wml = wml_m.loc[W.index]
    gross = W.mul(wml, axis=0)
    traded = W.apply(lambda w: turnover(w, replacement))
    cost = traded * tc_bps / 1e4
    ex = gross - cost
    total = ex.add(rf_m.loc[W.index], axis=0)
    return ex, total, traded


def capm(y, x):
    X = np.column_stack([np.ones(len(x)), x.values])
    b, *_ = np.linalg.lstsq(X, y.values, rcond=None)
    resid = y.values - X @ b
    s2 = resid @ resid / (len(y) - 2)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return b[0], b[1], b[0] / se[0], resid


def perf_table(tot, ex, cols):
    rows = {}
    mkt_ex, mkt_tot = ex["Market"], tot["Market"]
    for s in cols:
        r, e = tot[s].dropna(), ex[s].dropna()
        a, b, ta, res = capm(e, mkt_ex.loc[e.index])
        wealth = (1 + r).cumprod()
        is_mkt = s.startswith("Market")
        rel = r - mkt_tot.loc[r.index]
        rows[s] = {
            "Ann. average return": r.mean() * 12,
            "CAGR": wealth.iloc[-1] ** (12 / len(r)) - 1,
            "Ann. volatility": r.std() * np.sqrt(12),
            "Sharpe ratio": e.mean() / e.std() * np.sqrt(12),
            "Alpha (ann.)": 0.0 if s == "Market" else a * 12,
            "t(alpha)": np.nan if is_mkt else ta,
            "Beta": b,
            "Information ratio": np.nan if is_mkt else (a * 12) / (res.std(ddof=1) * np.sqrt(12)),
            "Information ratio vs market": np.nan if is_mkt else rel.mean() * 12 / (rel.std() * np.sqrt(12)),
            "Skewness": r.skew(),
            "Excess kurtosis": r.kurt(),
            "Worst month": r.min(),
            "Best month": r.max(),
            "Max drawdown": (wealth / wealth.cummax() - 1).min(),
            "Final value of $1": wealth.iloc[-1],
        }
    return pd.DataFrame(rows)


PCT_ROWS = ["Ann. average return", "CAGR", "Ann. volatility", "Alpha (ann.)", "Worst month", "Best month",
            "Max drawdown", "Cumulative return"]


GLOSS = {
    "Ann. average return": "Ann. average return (arithmetic mean × 12)",
    "CAGR": "CAGR (Compound Annual Growth Rate)",
    "Ann. volatility": "Ann. volatility (std. dev. × √12)",
    "Sharpe ratio": "Sharpe ratio (excess return over T-bills ÷ volatility)",
    "Alpha (ann.)": "Alpha (CAPM alpha, annualised)",
    "t(alpha)": "t(alpha) (t-statistic of CAPM alpha)",
    "Beta": "Beta (CAPM market beta)",
    "Information ratio": "Information ratio (alpha ÷ residual volatility)",
    "Information ratio vs market": "Information ratio vs market (return above market ÷ tracking error)",
    "Excess kurtosis": "Excess kurtosis (kurtosis − 3; fat tails if > 0)",
    "Max drawdown": "Max drawdown (largest peak-to-trough loss)",
    "Final value of $1": "Final value of $1 invested",
    "Sharpe": "Sharpe ratio", "Cumulative return": "Cumulative return",
    "Market (t)": "Market return (month t)", "Market 2Y (t-1)": "Market 2Y (24-month market return to t−1)",
    "β_MOM (t-1)": "β_MOM (momentum beta, t−1)", "σ̂ (t-1)": "σ̂ (forecast WML volatility, t−1)",
    "CI on": "CI on (crash indicator on)", "CVOL weight": "CVOL weight (on WML)", "CI weight": "CI weight (on WML)",
}


def spell_out(df):
    """Replace series codes and measure names by their spelled-out versions."""
    f = lambda x: LABELS.get(x, GLOSS.get(x, x)) if isinstance(x, str) else x
    return df.rename(index=f, columns=f)


def show(tbl):
    """Format a statistics table (rows = measures) as strings for display."""
    out = tbl.copy().astype(object)
    for rname in out.index:
        for c in out.columns:
            v = tbl.loc[rname, c]
            if pd.isna(v):
                out.loc[rname, c] = "–"
            elif rname in PCT_ROWS:
                out.loc[rname, c] = f"{v:.2%}"
            elif rname == "Final value of $1":
                out.loc[rname, c] = f"{v:,.2f}" if v < 100 else f"{v:,.0f}"
            else:
                out.loc[rname, c] = f"{v:.2f}"
    return spell_out(out)


def cum(r):
    c = (1 + r).cumprod()
    return pd.concat([pd.Series({r.index[0] - 1: 1.0}), c])


# =====================================================================================
# 3. Sidebar controls
# =====================================================================================
st.sidebar.title("Strategy settings")
weighting = st.sidebar.radio("Decile portfolios", ["Value-weighted", "Equal-weighted"],
                             help="The product uses value-weighted deciles, as in the thesis.")

try:
    mom_m, mom_d, ff_m, ff_d, sources = load_data(weighting)
except Exception as err:
    st.error(
        "Could not download data from the Kenneth R. French Data Library. "
        "The site may be temporarily down; please reload the page in a few minutes.\n\n"
        f"Details: {type(err).__name__}: {err}"
    )
    st.stop()

# return series (Section 3 of the notebook)
lo, hi = mom_m.columns[0], mom_m.columns[-1]
wml_m = (mom_m[hi] - mom_m[lo]).rename("WML")
wml_d = (mom_d[mom_d.columns[-1]] - mom_d[mom_d.columns[0]]).rename("WML")
rf_m = ff_m["RF"]
mkt_m = (ff_m["Mkt-RF"] + ff_m["RF"]).rename("Market")
mkt_ex_m = ff_m["Mkt-RF"]
mkt_ex_d = ff_d["Mkt-RF"]

last_month = min(wml_m.index[-1], mkt_m.index[-1])
months = [str(p) for p in pd.period_range("1929-02", last_month, freq="M")]
start_str, end_str = st.sidebar.select_slider(
    "Sample period", options=months, value=(months[0], months[-1]),
    help="1929-02 is the first month in which all signals exist (as in the thesis).",
)

st.sidebar.subheader("Allocation rule")
sigma_target = st.sidebar.slider("Target volatility (annual, %)", 4, 30, 12, 1,
                                 help="σ_target for CVOL (Constant-Volatility momentum) and CI (Crash-Indicator "
                                      "momentum). Notebook default: 12 %.") / 100
uncapped = st.sidebar.toggle("No leverage cap (as in the thesis)", value=False)
cap = None if uncapped else st.sidebar.slider(
    "Leverage cap |w|", 0.5, 3.0, 1.5, 0.1,
    help="Maximum weight on each leg. 1.5 means at most 150 % long and 150 % short (300 % gross). Product: 1.5.")
use_crash = st.sidebar.toggle("Crash indicator on", value=True,
                              help="Off: CI (Crash-Indicator momentum) never flips its sign, so it becomes identical to "
                                   "CVOL (Constant-Volatility momentum).")

st.sidebar.subheader("Trading costs")
tc_bps = st.sidebar.slider("Trading cost (bps = basis points, one-way, both legs)", 0, 100, 25, 1,
                           help="1 bp = 0.01 %. Charged on all notional traded by MOM, CVOL and CI. "
                                "Notebook base case: 25 bps.")
replacement = st.sidebar.slider("Replacement rate at the monthly re-sort (%)", 30, 100, 70, 5,
                                help="Assumed share of each decile leg sold and replaced each month. "
                                     "Notebook base case: 70 %.") / 100

market_fee = st.sidebar.slider("Market index-fund fee (% per year)", 0.0, 0.20, 0.05, 0.01,
                               help="Expense ratio charged to the market benchmark, as if held through a low-cost "
                                    "index fund (typical: 0.03–0.10 %). Notebook assumption: 0.05 %.")

with st.sidebar.expander("Advanced signal settings"):
    vol_window = st.number_input("Volatility window (trading days)", 21, 504, 126, 21)
    beta_window = st.number_input("Beta window (trading days)", 21, 504, 126, 21)
    bear_months = st.number_input("Bear-market look-back (months)", 6, 60, 24, 6)

# =====================================================================================
# 4. Run the backtest
# =====================================================================================
sig = build_signals(wml_d, wml_m, mkt_m, mkt_ex_d, int(vol_window), int(beta_window), int(bear_months))
start, end = pd.Period(start_str, "M"), pd.Period(end_str, "M")
idx = wml_m.loc[start:end].index
idx = idx[sig.loc[idx, "sigma_hat"].notna().values]           # drop months without a volatility forecast
if len(idx) < 24:
    st.warning("Please choose a sample period of at least 24 months with available signals.")
    st.stop()

W = make_weights(sig, idx, sigma_target, cap, use_crash)
ex_g, tot_g, traded = backtest(W, wml_m, rf_m, 0.0, replacement)
ex_n, tot_n, _ = backtest(W, wml_m, rf_m, tc_bps, replacement)

tot, ex = pd.DataFrame(index=idx), pd.DataFrame(index=idx)
for s in ["CI", "CVOL", "MOM"]:
    tot[s], ex[s] = tot_g[s], ex_g[s]
    tot[f"{s} net"], ex[f"{s} net"] = tot_n[s], ex_n[s]
tot["Market"], ex["Market"] = mkt_m.loc[idx], mkt_ex_m.loc[idx]
fee_m = market_fee / 100 / 12                                     # monthly index-fund fee
tot["Market net"], ex["Market net"] = tot["Market"] - fee_m, ex["Market"] - fee_m
tot["T-bills"], ex["T-bills"] = rf_m.loc[idx], 0.0

COLORS = {"CI net": "#1F3864", "CI": "#257de0", "CVOL net": "#f47230", "CVOL": "#f47230",
          "MOM net": "#00b894", "MOM": "#00b894", "Market net": "#444444", "Market": "#999999", "T-bills": "#b0b0b0"}
DASH = {"Market net": "dash", "Market": "dash", "T-bills": "dash", "CI": "dot", "CVOL": "dot", "MOM": "dot"}
NETS = ["CI net", "CVOL net", "MOM net", "Market net"]          # main comparison: everything after costs
GROSS = ["CI", "CVOL", "MOM", "Market"]                         # before costs, for attribution
STRATS_ALL = NETS + GROSS + ["T-bills"]
FEE_TXT = f"{market_fee:.2f} % p.a. index-fund fee"
LABELS = {   # series codes -> full names
    "CI net": "CI net (Crash-Indicator momentum, after trading costs)",
    "CVOL net": "CVOL net (Constant-Volatility momentum, after trading costs)",
    "MOM net": "MOM net (plain Momentum, after trading costs)",
    "Market net": f"Market net (US stock market index fund, after {FEE_TXT})",
    "CI": "CI gross (Crash-Indicator momentum, before costs)",
    "CVOL": "CVOL gross (Constant-Volatility momentum, before costs)",
    "MOM": "MOM gross (plain Momentum, before costs)",
    "Market": "Market gross (CRSP value-weighted US stock market, no fee)",
    "T-bills": "T-bills (one-month US Treasury bills, risk-free rate)",
}
NAMES = {"CI": "CI (Crash-Indicator momentum)", "CVOL": "CVOL (Constant-Volatility momentum)", "MOM": "MOM (plain Momentum)"}

# =====================================================================================
# 5. Page
# =====================================================================================
st.title("Risk-Managed Momentum: MOM (Momentum), CVOL (Constant-Volatility) and CI (Crash-Indicator) strategies")
st.caption(
    f"Backtest {idx[0]} to {idx[-1]} ({len(idx)} months, {len(idx) / 12:.1f} years) · "
    f"{weighting.lower()} deciles · target vol {sigma_target:.0%} · "
    f"cap {'none' if cap is None else f'|w| ≤ {cap:.1f}'} · crash indicator {'on' if use_crash else 'off'} · "
    f"costs {tc_bps} bps (basis points) one-way on both legs · replacement {replacement:.0%} · market after {FEE_TXT}. "
    "'net' = after costs (strategies: trading costs; market: index-fund fee); 'gross' = before costs."
)
if not use_crash:
    st.info("The crash indicator is switched off, so CI (Crash-Indicator momentum) never reverses its position "
            "and equals CVOL (Constant-Volatility momentum).")

T_all = perf_table(tot, ex, NETS + GROSS)

# headline numbers for the product (CI net)
k = st.columns(5)
k[0].metric("CI net (Crash-Indicator, after costs) – Sharpe ratio", f"{T_all.loc['Sharpe ratio', 'CI net']:.2f}",
            f"{T_all.loc['Sharpe ratio', 'CI net'] - T_all.loc['Sharpe ratio', 'Market net']:+.2f} vs market (net)")
k[1].metric("CI net – CAGR (Compound Annual Growth Rate)", f"{T_all.loc['CAGR', 'CI net']:.2%}",
            f"{T_all.loc['CAGR', 'CI net'] - T_all.loc['CAGR', 'Market net']:+.2%} vs market (net)")
k[2].metric("CI net – volatility", f"{T_all.loc['Ann. volatility', 'CI net']:.2%}")
k[3].metric("CI net – max drawdown", f"{T_all.loc['Max drawdown', 'CI net']:.1%}",
            f"market (net) {T_all.loc['Max drawdown', 'Market net']:.1%}", delta_color="off")
k[4].metric("Crash indicator on", f"{int(sig.loc[idx, 'crash'].sum()) if use_crash else 0} months",
            f"{sig.loc[idx, 'crash'].mean():.1%} of sample" if use_crash else "switched off", delta_color="off")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["Cumulative returns", "Performance table", "Crash periods", "Exposure & signals", "Cost sensitivity",
     "Method & data"])

# ---------------- Tab 1: cumulative returns ----------------
with tab1:
    c1, c2 = st.columns([3, 1])
    chosen = c1.multiselect("Series", STRATS_ALL, default=NETS + ["T-bills"], format_func=lambda x: LABELS[x],
                            help="Default: everything after costs, for a like-for-like comparison. Add 'gross' "
                                 "series to see results before costs.")
    log = c2.toggle("Log scale", value=True)
    fig = go.Figure()
    for s in chosen:
        c = cum(tot[s])
        fig.add_trace(go.Scatter(
            x=c.index.to_timestamp(how="end"), y=c.values, name=f"{LABELS[s]}: ${c.iloc[-1]:,.2f}",
            line=dict(color=COLORS[s], width=3 if s == "CI net" else 1.6, dash=DASH.get(s, "solid")),
            hovertemplate="%{x|%b %Y}: $%{y:,.2f}<extra>" + s + "</extra>"))
    fig.update_layout(title=f"Value of $1 invested, {idx[0]} to {idx[-1]}", height=520,
                      yaxis_type="log" if log else "linear", yaxis_title="Value of $1",
                      legend=dict(orientation="h", y=-0.15), margin=dict(t=50, b=10), hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    dd = go.Figure()
    for s in [x for x in chosen if x != "T-bills"]:
        w_ = cum(tot[s])
        d = w_ / w_.cummax() - 1
        dd.add_trace(go.Scatter(x=d.index.to_timestamp(how="end"), y=d.values * 100,
                                name=f"{LABELS[s]}: max {d.min():.0%}",
                                line=dict(color=COLORS[s], width=1.4, dash=DASH.get(s, "solid"))))
    dd.update_layout(title="Drawdown from previous peak (%)", height=360, yaxis_title="%",
                     legend=dict(orientation="h", y=-0.2), margin=dict(t=50, b=10))
    st.plotly_chart(dd, width="stretch")

# ---------------- Tab 2: performance table ----------------
with tab2:
    st.subheader("Performance after costs (net) and before costs (gross)")
    st.markdown(
        f"**Net** columns: MOM, CVOL and CI after {tc_bps} bps (basis points) one-way trading costs on both legs, "
        f"and the market after a {FEE_TXT}, so all four are compared like for like. **Gross** columns are before "
        "costs. Sharpe ratio uses excess returns over T-bills (one-month Treasury bills); alpha and beta come from a "
        "CAPM (Capital Asset Pricing Model) regression on the gross market excess return.")
    st.dataframe(show(T_all), width="stretch", height=560)

    st.markdown("**Average monthly turnover** (notional traded per $ of capital, both legs)")
    st.dataframe(pd.DataFrame({NAMES[s]: [f"{traded[s].mean():.2f}"] for s in ["CI", "CVOL", "MOM"]},
                              index=["Turnover"]), width="stretch")
    st.download_button(
        "Download monthly backtest (CSV)",
        pd.concat([W.add_prefix("w_"), sig.loc[idx], tot.add_prefix("ret_")], axis=1).to_csv().encode(),
        file_name="monthly_backtest.csv", mime="text/csv")

# ---------------- Tab 3: crash periods ----------------
with tab3:
    st.subheader("Behaviour in the main momentum-crash periods")
    periods = [("1930-01", "1939-12", "1930s"), ("2000-01", "2009-12", "2000s"),
               ("2019-01", str(idx[-1]), f"2019–{idx[-1]}")]
    # keep only the part of each period inside the chosen sample
    periods = [(max(pd.Period(a, "M"), idx[0]), min(pd.Period(b, "M"), idx[-1]), t) for a, b, t in periods]
    periods = [(a, b, t) for a, b, t in periods if len(tot.loc[a:b]) >= 12]
    if not periods:
        st.info("The chosen sample does not cover any of the crash periods (1930s, 2000s, 2019 onwards).")
    else:
        crash_series = NETS
        fig = make_subplots(rows=1, cols=len(periods), subplot_titles=[f"{t} ({a}–{b})" for a, b, t in periods])
        crash_rows = []
        for j, (a, b, t) in enumerate(periods, start=1):
            for s in crash_series:
                c = cum(tot.loc[a:b, s])
                fig.add_trace(go.Scatter(x=c.index.to_timestamp(how="end"), y=c.values, name=LABELS[s], legendgroup=s,
                                         showlegend=(j == 1),
                                         line=dict(color=COLORS[s], width=2.4 if s == "CI net" else 1.4,
                                                   dash=DASH.get(s, "solid"))), row=1, col=j)
            t_ = perf_table(tot.loc[a:b], ex.loc[a:b], crash_series)
            for s in crash_series:
                crash_rows.append({"Period": t, "Strategy": LABELS[s],
                                   "Cumulative return": f"{t_.loc['Final value of $1', s] - 1:.1%}",
                                   "Worst month": f"{t_.loc['Worst month', s]:.1%}",
                                   "Max drawdown": f"{t_.loc['Max drawdown', s]:.1%}",
                                   "Sharpe": f"{t_.loc['Sharpe ratio', s]:.2f}",
                                   "Skewness": f"{t_.loc['Skewness', s]:.2f}",
                                   "Excess kurtosis": f"{t_.loc['Excess kurtosis', s]:.2f}"})
        fig.update_layout(height=420, legend=dict(orientation="h", y=-0.15), margin=dict(t=60, b=10),
                          title="Cumulative total return after costs in each period (each panel starts at 1)")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(pd.DataFrame(crash_rows).set_index(["Period", "Strategy"]), width="stretch")

    st.subheader("The ten worst MOM (plain Momentum, gross) months and what the strategies did")
    worst = tot["MOM"].nsmallest(10).index
    T4 = pd.DataFrame({
        "MOM": tot.loc[worst, "MOM"], "MOM net": tot.loc[worst, "MOM net"], "CVOL": tot.loc[worst, "CVOL"],
        "CVOL net": tot.loc[worst, "CVOL net"], "CI": tot.loc[worst, "CI"],
        "CI net": tot.loc[worst, "CI net"], "Market (t)": mkt_m.loc[worst],
        "Market 2Y (t-1)": sig.loc[worst, "mkt_2y"], "β_MOM (t-1)": sig.loc[worst, "beta_mom"],
        "σ̂ (t-1)": sig.loc[worst, "sigma_hat"],
        "CI on": sig.loc[worst, "crash"] & use_crash,
        "CVOL weight": W.loc[worst, "CVOL"], "CI weight": W.loc[worst, "CI"],
    })
    T4.index = T4.index.astype(str)
    fmts = {c: "{:.1%}" for c in ["MOM", "MOM net", "CVOL", "CVOL net", "CI", "CI net", "Market (t)", "Market 2Y (t-1)"]}
    fmts |= {"β_MOM (t-1)": "{:.2f}", "σ̂ (t-1)": "{:.2f}", "CVOL weight": "{:.2f}", "CI weight": "{:.2f}"}
    T4f = T4.astype(object)
    for c, f in fmts.items():
        T4f[c] = ["–" if pd.isna(v) else f.format(v) for v in T4[c]]
    st.dataframe(spell_out(T4f), width="stretch")

# ---------------- Tab 4: exposure and signals ----------------
with tab4:
    t = W.index.to_timestamp()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.06,
                        subplot_titles=["Weight on WML (Winners Minus Losers; shaded: crash indicator on)",
                                        "σ̂: forecast WML volatility (annualised)"])
    if use_crash:
        on = sig.loc[idx, "crash"].values
        # shade each crash month
        for ts, flag in zip(t, on):
            if flag:
                fig.add_vrect(x0=ts, x1=ts + pd.offsets.MonthEnd(1), fillcolor=COLORS["CI"], opacity=0.15,
                              line_width=0, row="all", col=1)
    fig.add_trace(go.Scatter(x=t, y=W["CI"], name="CI (Crash-Indicator) weight", line=dict(color=COLORS["CI"], width=1.2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=W["CVOL"], name="CVOL (Constant-Volatility) weight", line=dict(color=COLORS["CVOL"], width=1, dash="dot")),
                  row=1, col=1)
    fig.add_hline(y=1, line=dict(color="#666666", dash="dash", width=1), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=sig.loc[idx, "sigma_hat"], name="σ̂", line=dict(color="#191919", width=1)),
                  row=2, col=1)
    fig.update_layout(height=600, legend=dict(orientation="h", y=-0.1), margin=dict(t=50, b=10))
    st.plotly_chart(fig, width="stretch")

    a = W["CI"].abs()
    cap_txt = f"{int((a >= cap - 1e-9).sum())} months at the cap" if cap is not None else "no cap"
    st.markdown(
        f"Momentum exposure |w| of CI (Crash-Indicator momentum): average **{a.mean():.2f}**, maximum **{a.max():.2f}** ({cap_txt}). "
        f"Gross equity exposure 2|w|: average **{2 * a.mean():.0%}**, maximum **{2 * a.max():.0%}**; net exposure 0 %.  \n"
        f"Latest month ({idx[-1]}): forecast volatility {sig.loc[idx[-1], 'sigma_hat']:.0%}, "
        f"CI weight {W.loc[idx[-1], 'CI']:.2f}, crash indicator "
        f"{'on' if (use_crash and sig.loc[idx[-1], 'crash']) else 'off'}.")

# ---------------- Tab 5: cost sensitivity ----------------
with tab5:
    st.subheader("Sharpe ratio after costs as a function of the trading cost")
    grid = np.arange(0, 101, 2)
    curves = {s: [] for s in ["CI", "CVOL", "MOM"]}
    for c in grid:
        e_, _, _ = backtest(W, wml_m, rf_m, c, replacement)
        for s in curves:
            curves[s].append(e_[s].mean() / e_[s].std() * np.sqrt(12))
    mkt_sr = T_all.loc["Sharpe ratio", "Market net"]
    fig = go.Figure()
    for s, v in curves.items():
        fig.add_trace(go.Scatter(x=grid, y=v, name=NAMES[s] + ", after costs", line=dict(color=COLORS[s], width=2)))
    fig.add_hline(y=mkt_sr, line=dict(color=COLORS["Market net"], dash="dash"),
                  annotation_text=f"Market net Sharpe {mkt_sr:.2f} (after {FEE_TXT})", annotation_position="top right")
    fig.add_vline(x=tc_bps, line=dict(color="#999999", dash="dot"), annotation_text=f"chosen: {tc_bps} bps")
    fig.update_layout(height=420, xaxis_title="One-way trading cost (bps = basis points, both legs)", yaxis_title="Sharpe ratio",
                      legend=dict(orientation="h", y=-0.2), margin=dict(t=30, b=10))
    st.plotly_chart(fig, width="stretch")
    above = grid[np.array(curves["CI"]) > mkt_sr]
    if len(above) == 0:
        st.markdown("CI (Crash-Indicator momentum) does not beat the market Sharpe ratio even at zero cost in this sample.")
    elif above.max() == grid.max():
        st.markdown(f"CI (Crash-Indicator momentum) beats the market Sharpe ratio at every cost up to {grid.max()} bps.")
    else:
        st.markdown(f"**Break-even cost:** CI (Crash-Indicator momentum) keeps a higher Sharpe ratio than the market (after its fee) up to about "
                    f"**{above.max()} bps** one-way.")

# ---------------- Tab 6: method and data ----------------
with tab6:
    st.markdown(r"""
**Strategies** (weights decided at the start of month *t* with data up to the end of month *t−1*)

| Code | Rule |
|---|---|
| **MOM** (Momentum) | $w_t = 1$: long winner decile (Hi PRIOR), short loser decile (Lo PRIOR) |
| **CVOL** (Constant-Volatility momentum) | $w_t = \sigma_{target}/\hat\sigma_t$, with $\hat\sigma^2_t = 21\sum_{j=0}^{125} r^2_{WML,d-j}/126$, annualised ×12 |
| **CI** (Crash-Indicator momentum) | as CVOL, but $w_t = -\sigma_{target}/\hat\sigma_t$ when the crash indicator $I_{C,t-1}=1$ |

**Crash indicator:** bear market (cumulative market return over the last 24 months < 0) **and** a positive
market return in month *t−1* (rebound) **and** a negative momentum beta (OLS of the last 126 daily WML returns
on the daily market excess return). The rebound indicator is lagged one month so that the rule is tradeable.

**Returns:** the investor holds capital in T-bills and adds the long-short overlay: $R_t = R_{f,t} + w_t\,WML_t$.
The leverage cap limits $|w|$ (size of each leg); gross equity exposure is $2|w|$.

**Trading costs:** one-way bps on all notional traded, counting **both legs**. Each month a share of each leg
(the replacement rate) is re-sorted, and changes in exposure and sign flips are traded in full:
turnover $= 2\,[\,|w_t| + |w_{t-1}| - 2\,\text{kept}\,(1-\text{replacement})\,]$.

**Market benchmark after costs:** the market is charged the index-fund fee chosen in the sidebar
(default 0.05 % a year), so that it is compared with the strategies on an after-cost basis too.

**Abbreviations:** MOM = Momentum · CVOL = Constant-Volatility momentum · CI = Crash-Indicator momentum ·
WML = Winners Minus Losers · net / gross = after / before costs · bps = basis points (0.01 %) ·
CAGR = Compound Annual Growth Rate · CAPM = Capital Asset Pricing Model · T-bills = one-month US Treasury bills ·
CRSP = Center for Research in Security Prices · σ̂ = forecast volatility · β_MOM = momentum beta.

**Data:** Kenneth R. French Data Library (10 portfolios formed on prior 12-2 return, monthly and daily;
Fama/French 3 factors, monthly and daily), downloaded when the app starts and cached for 24 hours.
""")
    st.markdown("**Data source used in this session:**")
    for kname, v in sources.items():
        st.markdown(f"- {kname}: {v}")
    st.caption("References: Jegadeesh & Titman (1993); Barroso & Santa-Clara (2015); Dierkes & Krupski (2022); "
               "Mellenthin (2025), *The Momentum Strategy and Its Crashes*.")
