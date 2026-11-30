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

st.set_page_config(page_title="Crash-Managed Momentum", page_icon="🛡️", layout="wide")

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
# 3. Look and feel: logo, icons and small styles (all embedded, no extra files needed)
# =====================================================================================
import base64


def svg_img(svg, height):
    """Turn an SVG string into an <img> tag (base64), so no image files are needed."""
    b64 = base64.b64encode(svg.encode()).decode()
    return f'<img src="data:image/svg+xml;base64,{b64}" height="{height}" style="vertical-align:middle">'


LOGO_SVG = ("""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#257de0"/><stop offset="1" stop-color="#1F3864"/></linearGradient></defs>
<path d="M32 3 L56 12 V30 C56 45 46 56 32 61 C18 56 8 45 8 30 V12 Z" fill="url(#g)"/>
<polyline points="16,42 26,32 33,38 47,22" fill="none" stroke="#fff" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
<polyline points="39,21 48,21 48,30" fill="none" stroke="#fff" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
</svg>""")
LOGO = svg_img(LOGO_SVG, 64)


def icon(body, color):
    return svg_img(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40"><circle cx="20" cy="20" r="19" fill="{color}"/>'
                   f'<g fill="none" stroke="#fff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round">{body}</g></svg>', 38)


ICONS = {   # simple white line icons on coloured circles
    "MOM": icon('<polyline points="10,27 17,20 22,24 30,13"/><polyline points="24,13 30,13 30,19"/>', "#00b894"),
    "CVOL": icon('<path d="M9 20 C12 12 15 12 18 20 S24 28 27 20 S31 14 32 18"/><line x1="8" y1="29" x2="32" y2="29"/>', "#f47230"),
    "CI": icon('<path d="M20 9 L29 12.5 V20 C29 25.5 25 29.5 20 31 C15 29.5 11 25.5 11 20 V12.5 Z"/><polyline points="16,20 19,23 24,17"/>', "#1F3864"),
    "Market": icon('<line x1="11" y1="29" x2="29" y2="29"/><line x1="14" y1="27" x2="14" y2="19"/><line x1="20" y1="27" x2="20" y2="13"/><line x1="26" y1="27" x2="26" y2="16"/>', "#666666"),
}

st.markdown("""
<style>
.hero-title {font-size: 2.4rem; font-weight: 800; line-height: 1.1; margin: 0;}
.hero-sub {font-size: 1.1rem; opacity: 0.75; margin: 0.2rem 0 0 0;}
.explain {font-size: 0.86rem; opacity: 0.85; line-height: 1.45; margin-top: 0.6rem;}
.card {border: 1px solid rgba(128,128,128,0.25); border-radius: 12px; padding: 0.7rem 0.8rem; height: 100%;
       background: rgba(128,128,128,0.06);}
.card-head {display: flex; align-items: center; gap: 0.55rem; margin-bottom: 0.3rem;}
.card-code {font-weight: 800; font-size: 1.0rem; line-height: 1.1;}
.card-name {font-size: 0.78rem; opacity: 0.7;}
.card-text {font-size: 0.8rem; opacity: 0.85; line-height: 1.35;}
.small-note {font-size: 0.78rem; opacity: 0.7;}
</style>""", unsafe_allow_html=True)

# =====================================================================================
# 4. Sidebar: the main controls first, everything else under "Advanced settings"
# =====================================================================================
st.sidebar.markdown(svg_img(LOGO_SVG, 30) + " &nbsp;<b>Your settings</b>", unsafe_allow_html=True)
st.sidebar.caption("Move the sliders and every chart and table updates instantly.")
main_box = st.sidebar.container()


def reset_settings():
    for key in [k for k in st.session_state if str(k).startswith("w_")]:
        del st.session_state[key]


adv = st.sidebar.expander("⚙️ Advanced settings")

with adv:
    weighting = st.radio("Decile portfolios", ["Value-weighted", "Equal-weighted"], key="w_weight",
                         help="The product uses value-weighted deciles, as in the thesis.")
    uncapped = st.toggle("No leverage cap (as in the thesis)", value=False, key="w_uncapped")
    replacement = st.slider("Replacement rate at the monthly re-sort (%)", 30, 100, 70, 5, key="w_repl",
                            help="Assumed share of each decile leg sold and replaced each month. Base case: 70 %.") / 100
    market_fee = st.slider("Market index-fund fee (% per year)", 0.0, 0.20, 0.05, 0.01, key="w_fee",
                           help="Charged to the market benchmark, as if held through a low-cost index fund "
                                "(typical: 0.03–0.10 %). Base case: 0.05 %.")
    vol_window = st.number_input("Volatility window (trading days)", 21, 504, 126, 21, key="w_volw")
    beta_window = st.number_input("Beta window (trading days)", 21, 504, 126, 21, key="w_betaw")
    bear_months = st.number_input("Bear-market look-back (months)", 6, 60, 24, 6, key="w_bear")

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
with main_box:
    start_str, end_str = st.select_slider(
        "📅 Sample period", options=months, value=(months[0], months[-1]), key="w_period",
        help="1929-02 is the first month in which all signals exist (as in the thesis).")
    sigma_target = st.slider("🎯 Target volatility (% per year)", 4, 30, 12, 1, key="w_sigma",
                             help="The risk level CVOL and CI aim for. Base case: 12 %.") / 100
    cap = None if uncapped else st.slider(
        "⚖️ Leverage cap", 0.5, 3.0, 1.5, 0.1, key="w_cap",
        help="Maximum position on each side. 1.5 = at most 150 % long and 150 % short. Base case: 1.5.")
    tc_bps = st.slider("💸 Trading cost (bps per trade)", 0, 100, 25, 1, key="w_tc",
                       help="1 bp (basis point) = 0.01 %. Charged on everything traded, on both legs. Base case: 25 bps.")
    use_crash = st.toggle("🛡️ Crash indicator on", value=True, key="w_crash",
                          help="Off: CI never flips its position, so it becomes the same as CVOL.")
    st.button("↺ Reset to base case", on_click=reset_settings)

# =====================================================================================
# 5. Run the backtest
# =====================================================================================
sig = build_signals(wml_d, wml_m, mkt_m, mkt_ex_d, int(vol_window), int(beta_window), int(bear_months))
start, end = pd.Period(start_str, "M"), pd.Period(end_str, "M")
idx = wml_m.loc[start:end].index
idx = idx[sig.loc[idx, "sigma_hat"].notna().values]           # drop months without a volatility forecast
if len(idx) < 24:
    st.warning("Please choose a sample period of at least 24 months.")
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
          "MOM net": "#00b894", "MOM": "#00b894", "Market net": "#666666", "Market": "#999999", "T-bills": "#b0b0b0"}
DASH = {"Market net": "dash", "Market": "dash", "T-bills": "dash", "CI": "dot", "CVOL": "dot", "MOM": "dot"}
NETS = ["CI net", "CVOL net", "MOM net", "Market net"]          # main comparison: everything after costs
GROSS = ["CI", "CVOL", "MOM", "Market"]                         # before costs
FEE_TXT = f"{market_fee:.2f} % p.a. index-fund fee"
LABELS = {   # series codes -> full names (legends, hover)
    "CI net": "CI – Crash-Indicator momentum (after costs)",
    "CVOL net": "CVOL – Constant-Volatility momentum (after costs)",
    "MOM net": "MOM – plain Momentum (after costs)",
    "Market net": "Market – US stock index fund (after fee)",
    "CI": "CI – Crash-Indicator momentum (before costs)",
    "CVOL": "CVOL – Constant-Volatility momentum (before costs)",
    "MOM": "MOM – plain Momentum (before costs)",
    "Market": "Market – US stock market (no fee)",
    "T-bills": "T-bills – one-month US Treasury bills (cash)",
}
SHORT = {   # compact column headers for tables
    "CI net": "🛡️ CI", "CVOL net": "〰️ CVOL", "MOM net": "🚀 MOM", "Market net": "🏛️ Market",
    "CI": "CI (gross)", "CVOL": "CVOL (gross)", "MOM": "MOM (gross)", "Market": "Market (gross)",
}
NAMES = {"CI": "CI (Crash-Indicator)", "CVOL": "CVOL (Constant-Volatility)", "MOM": "MOM (plain Momentum)"}

# =====================================================================================
# 6. Page
# =====================================================================================
h1, h2 = st.columns([1, 14], vertical_alignment="center")
h1.markdown(LOGO, unsafe_allow_html=True)
h2.markdown('<div class="hero-title">Crash-Managed Momentum</div>'
            '<div class="hero-sub">Ride the winners, dodge the crashes: a US momentum strategy with volatility '
            'control and a crash warning signal.</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="explain"><b>What we did.</b> Every month we buy the 10 % of US stocks that rose most over the past '
    'year (“winners”) and short-sell the 10 % that fell most (“losers”); this long-short return is called '
    '<b>WML</b> (Winners Minus Losers). Momentum earns high returns but suffers rare, violent crashes, usually '
    'when the market rebounds after a bear market. We add two safety rules: we scale the position so its risk '
    'stays near a target, and we flip the position when a crash warning is on. We backtest from 1929 on data '
    'from the Kenneth R. French Data Library, after trading costs, and compare with simply holding the US stock '
    'market.</div>', unsafe_allow_html=True)

cards = [
    ("MOM", "Momentum", "The plain strategy: always long winners and short losers, same size every month."),
    ("CVOL", "Constant-Volatility momentum", "MOM, but the position is shrunk when momentum has been risky and "
                                             "enlarged when it has been calm, to keep risk near the target."),
    ("CI", "Crash-Indicator momentum · our product", "CVOL plus a crash warning: after a bear market, when the "
                                                     "market bounces back, the position is reversed."),
    ("Market", "US stock market benchmark", "What an investor gets from a low-cost index fund holding the whole "
                                            "US stock market (after a small fund fee)."),
]
cc = st.columns(4)
for col, (code, name, text) in zip(cc, cards):
    col.markdown(f'<div class="card"><div class="card-head">{ICONS[code]}<div><div class="card-code">{code}</div>'
                 f'<div class="card-name">{name}</div></div></div><div class="card-text">{text}</div></div>',
                 unsafe_allow_html=True)

st.markdown(
    f'<div class="small-note" style="margin-top:0.6rem">Showing {idx[0]} to {idx[-1]} ({len(idx) / 12:.0f} years) · '
    f'all results <b>after costs</b>: strategies pay {tc_bps} bps per trade, the market pays a {FEE_TXT}.'
    + ('' if use_crash else ' · <b>Crash indicator is off</b>, so CI = CVOL.') + '</div>', unsafe_allow_html=True)

T_all = perf_table(tot, ex, NETS + GROSS)

# headline numbers
st.write("")
k = st.columns(4)
k[0].metric("🛡️ CI Sharpe ratio", f"{T_all.loc['Sharpe ratio', 'CI net']:.2f}",
            f"{T_all.loc['Sharpe ratio', 'CI net'] - T_all.loc['Sharpe ratio', 'Market net']:+.2f} vs market",
            help="Return above cash per unit of risk. Higher is better.")
k[1].metric("📈 CI return per year", f"{T_all.loc['CAGR', 'CI net']:.1%}",
            f"{T_all.loc['CAGR', 'CI net'] - T_all.loc['CAGR', 'Market net']:+.1%} vs market",
            help="CAGR (Compound Annual Growth Rate), after costs.")
k[2].metric("🌊 CI volatility", f"{T_all.loc['Ann. volatility', 'CI net']:.1%}",
            f"{T_all.loc['Ann. volatility', 'CI net'] - T_all.loc['Ann. volatility', 'Market net']:+.1%} vs market",
            delta_color="inverse", help="How much returns swing per year. Lower is calmer.")
k[3].metric("📉 CI worst fall", f"{T_all.loc['Max drawdown', 'CI net']:.1%}",
            f"market {T_all.loc['Max drawdown', 'Market net']:.1%}", delta_color="off",
            help="Max drawdown: the largest drop from a peak to a later low.")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["📈 Growth of $1", "📊 Key numbers", "💥 Crash periods", "🎚️ Position & signals", "💸 Cost check",
     "📘 Method & data"])

# ---------------- Tab 1: cumulative returns ----------------
with tab1:
    c1, c2 = st.columns([4, 1])
    chosen = c1.multiselect("Lines to show", NETS + GROSS + ["T-bills"], default=NETS,
                            format_func=lambda x: LABELS[x])
    log = c2.toggle("Log scale", value=True, help="Log scale makes long histories easier to compare.")
    fig = go.Figure()
    for s in chosen:
        c = cum(tot[s])
        fig.add_trace(go.Scatter(
            x=c.index.to_timestamp(how="end"), y=c.values, name=f"{LABELS[s]}: ${c.iloc[-1]:,.0f}",
            line=dict(color=COLORS[s], width=3.2 if s == "CI net" else 1.6, dash=DASH.get(s, "solid")),
            hovertemplate="%{x|%b %Y}: $%{y:,.2f}<extra>" + s + "</extra>"))
    fig.update_layout(title=f"What $1 invested in {idx[0]} would be worth", height=500,
                      yaxis_type="log" if log else "linear", yaxis_title="Value of $1",
                      legend=dict(orientation="h", y=-0.15), margin=dict(t=50, b=10), hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    with st.expander("Show drawdowns (falls from previous peak)"):
        dd = go.Figure()
        for s in [x for x in chosen if x != "T-bills"]:
            w_ = cum(tot[s])
            d = w_ / w_.cummax() - 1
            dd.add_trace(go.Scatter(x=d.index.to_timestamp(how="end"), y=d.values * 100,
                                    name=f"{LABELS[s]}: max {d.min():.0%}",
                                    line=dict(color=COLORS[s], width=1.4, dash=DASH.get(s, "solid"))))
        dd.update_layout(height=340, yaxis_title="%", legend=dict(orientation="h", y=-0.2), margin=dict(t=20, b=10))
        st.plotly_chart(dd, width="stretch")

# ---------------- Tab 2: key numbers ----------------
KEY_ROWS = {   # measure -> (short label, explanation, format)
    "CAGR": ("Return per year", "CAGR: Compound Annual Growth Rate", "{:.1%}"),
    "Ann. volatility": ("Volatility", "how much returns swing per year", "{:.1%}"),
    "Sharpe ratio": ("Sharpe ratio", "return above cash per unit of risk", "{:.2f}"),
    "Max drawdown": ("Max drawdown", "largest fall from a peak", "{:.1%}"),
    "Alpha (ann.)": ("Alpha", "extra return per year not explained by the market, CAPM", "{:.2%}"),
    "Beta": ("Beta", "sensitivity to the stock market", "{:.2f}"),
}


def key_table(T, cols):
    out = pd.DataFrame({SHORT[c]: [f.format(T.loc[m, c]) for m, (_, _, f) in KEY_ROWS.items()] for c in cols})
    out.index = [f"{lab} ({expl})" for lab, expl, _ in KEY_ROWS.values()]
    return out


with tab2:
    st.markdown("##### Key numbers after costs")
    st.dataframe(key_table(T_all, NETS), width="stretch")
    st.markdown('<div class="small-note">🛡️ CI = Crash-Indicator momentum · 〰️ CVOL = Constant-Volatility momentum · '
                '🚀 MOM = plain Momentum · 🏛️ Market = US stock index fund. Strategies after '
                f'{tc_bps} bps trading costs; market after a {FEE_TXT}. Alpha and beta from a CAPM (Capital Asset '
                'Pricing Model) regression on the market.</div>', unsafe_allow_html=True)
    if st.toggle("Also show results before costs (gross)"):
        st.dataframe(key_table(T_all, GROSS), width="stretch")
    with st.expander("Full statistics table (all measures)"):
        st.dataframe(show(T_all), width="stretch")
    st.download_button(
        "⬇️ Download monthly backtest (CSV)",
        pd.concat([W.add_prefix("w_"), sig.loc[idx], tot.add_prefix("ret_")], axis=1).to_csv().encode(),
        file_name="monthly_backtest.csv", mime="text/csv")

# ---------------- Tab 3: crash periods ----------------
with tab3:
    st.markdown("##### How did each strategy do in the big momentum crashes?")
    periods = [("1930-01", "1939-12", "1930s"), ("2000-01", "2009-12", "2000s"),
               ("2019-01", str(idx[-1]), f"2019–{idx[-1]}")]
    periods = [(max(pd.Period(a, "M"), idx[0]), min(pd.Period(b, "M"), idx[-1]), t) for a, b, t in periods]
    periods = [(a, b, t) for a, b, t in periods if len(tot.loc[a:b]) >= 12]
    if not periods:
        st.info("The chosen sample does not cover any of the crash periods (1930s, 2000s, 2019 onwards).")
    else:
        fig = make_subplots(rows=1, cols=len(periods), subplot_titles=[f"{t} ({a}–{b})" for a, b, t in periods])
        crash_rows = {}
        for j, (a, b, t) in enumerate(periods, start=1):
            for s in NETS:
                c = cum(tot.loc[a:b, s])
                fig.add_trace(go.Scatter(x=c.index.to_timestamp(how="end"), y=c.values, name=LABELS[s], legendgroup=s,
                                         showlegend=(j == 1),
                                         line=dict(color=COLORS[s], width=2.6 if s == "CI net" else 1.4,
                                                   dash=DASH.get(s, "solid"))), row=1, col=j)
            t_ = perf_table(tot.loc[a:b], ex.loc[a:b], NETS)
            for s in NETS:
                r_ = crash_rows.setdefault(SHORT[s], {})
                r_[(t, "Total return")] = f"{t_.loc['Final value of $1', s] - 1:.0%}"
                r_[(t, "Worst month")] = f"{t_.loc['Worst month', s]:.1%}"
                r_[(t, "Max drawdown")] = f"{t_.loc['Max drawdown', s]:.0%}"
        fig.update_layout(height=400, legend=dict(orientation="h", y=-0.15), margin=dict(t=60, b=10),
                          title="Growth of $1 in each period, after costs")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(pd.DataFrame(crash_rows).T, width="stretch")
        st.caption("After costs. Max drawdown = largest fall from a peak within the period.")

    with st.expander("The ten worst months for plain momentum, and what the strategies did"):
        worst = tot["MOM"].nsmallest(10).index
        T4 = pd.DataFrame({
            "🚀 MOM": tot.loc[worst, "MOM net"], "〰️ CVOL": tot.loc[worst, "CVOL net"], "🛡️ CI": tot.loc[worst, "CI net"],
            "Market": mkt_m.loc[worst], "Crash warning on?": np.where(sig.loc[worst, "crash"] & use_crash, "yes", "no"),
            "CI position": W.loc[worst, "CI"],
        })
        T4.index = T4.index.astype(str)
        st.dataframe(T4.style.format({c: "{:.1%}" for c in ["🚀 MOM", "〰️ CVOL", "🛡️ CI", "Market"]}
                                     | {"CI position": "{:+.2f}"}), width="stretch")
        st.caption("Returns after costs. CI position = weight on WML; negative means the position was reversed.")

# ---------------- Tab 4: exposure and signals ----------------
with tab4:
    t = W.index.to_timestamp()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.08,
                        subplot_titles=["Position size on WML (shaded months: crash warning on, CI reversed)",
                                        "Forecast momentum risk σ̂ (volatility per year)"])
    if use_crash:
        for ts, flag in zip(t, sig.loc[idx, "crash"].values):
            if flag:
                fig.add_vrect(x0=ts, x1=ts + pd.offsets.MonthEnd(1), fillcolor=COLORS["CI"], opacity=0.15,
                              line_width=0, row="all", col=1)
    fig.add_trace(go.Scatter(x=t, y=W["CI"], name="CI position", line=dict(color=COLORS["CI net"], width=1.3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=W["CVOL"], name="CVOL position", line=dict(color=COLORS["CVOL"], width=1, dash="dot")),
                  row=1, col=1)
    fig.add_hline(y=1, line=dict(color="#666666", dash="dash", width=1), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=sig.loc[idx, "sigma_hat"], name="σ̂", line=dict(color="#888888", width=1)),
                  row=2, col=1)
    fig.update_layout(height=560, legend=dict(orientation="h", y=-0.1), margin=dict(t=50, b=10))
    st.plotly_chart(fig, width="stretch")

    a = W["CI"].abs()
    m = st.columns(4)
    m[0].metric("Average position |w|", f"{a.mean():.2f}")
    m[1].metric("Largest position |w|", f"{a.max():.2f}")
    m[2].metric("Months at the cap", "no cap" if cap is None else f"{int((a >= cap - 1e-9).sum())}")
    m[3].metric(f"Crash warning in {idx[-1]}", "ON" if (use_crash and sig.loc[idx[-1], "crash"]) else "off")
    st.caption("A position of 1 means $1 long winners and $1 short losers per $1 of capital (same as MOM). "
               "The dashed line marks 1.")

# ---------------- Tab 5: cost sensitivity ----------------
with tab5:
    st.markdown("##### How high can trading costs go before CI stops beating the market?")
    grid = np.arange(0, 101, 2)
    curves = {s: [] for s in ["CI", "CVOL", "MOM"]}
    for c in grid:
        e_, _, _ = backtest(W, wml_m, rf_m, c, replacement)
        for s in curves:
            curves[s].append(e_[s].mean() / e_[s].std() * np.sqrt(12))
    mkt_sr = T_all.loc["Sharpe ratio", "Market net"]
    fig = go.Figure()
    for s, v in curves.items():
        fig.add_trace(go.Scatter(x=grid, y=v, name=NAMES[s], line=dict(color=COLORS[f"{s} net"], width=2.4 if s == "CI" else 1.6)))
    fig.add_hline(y=mkt_sr, line=dict(color=COLORS["Market net"], dash="dash"),
                  annotation_text=f"Market Sharpe {mkt_sr:.2f}", annotation_position="top right")
    fig.add_vline(x=tc_bps, line=dict(color="#999999", dash="dot"), annotation_text=f"your setting: {tc_bps} bps")
    fig.update_layout(height=420, xaxis_title="Trading cost (bps per trade, 1 bp = 0.01 %)", yaxis_title="Sharpe ratio",
                      legend=dict(orientation="h", y=-0.2), margin=dict(t=30, b=10))
    st.plotly_chart(fig, width="stretch")
    above = grid[np.array(curves["CI"]) > mkt_sr]
    if len(above) == 0:
        st.info("In this sample, CI does not beat the market's Sharpe ratio even with zero trading costs.")
    elif above.max() == grid.max():
        st.success(f"CI beats the market's Sharpe ratio at every cost up to {grid.max()} bps.")
    else:
        st.success(f"**Break-even:** CI beats the market's Sharpe ratio as long as trading costs stay below about "
                   f"**{above.max()} bps** per trade.")

# ---------------- Tab 6: method and data ----------------
with tab6:
    st.markdown(r"""
**Strategies** (each month's position uses only data available at the end of the previous month)

| Code | Full name | Rule |
|---|---|---|
| **MOM** | Momentum | $w_t = 1$: long winner decile (Hi PRIOR), short loser decile (Lo PRIOR) |
| **CVOL** | Constant-Volatility momentum | $w_t = \sigma_{target}/\hat\sigma_t$, with $\hat\sigma$ from the last 126 daily WML returns |
| **CI** | Crash-Indicator momentum | as CVOL, but $w_t = -\sigma_{target}/\hat\sigma_t$ when the crash indicator is on |

**Crash indicator:** bear market (market return over the last 24 months < 0) **and** a positive market return
last month (rebound) **and** a negative momentum beta (β_MOM, from the last 126 daily returns).

**Returns:** capital is held in T-bills (one-month US Treasury bills) and the long-short position is added:
$R_t = R_{f,t} + w_t\,WML_t$. The leverage cap limits $|w|$, the size of each leg.

**Trading costs:** charged per trade on everything bought and sold, on **both legs**. Each month a share of each
leg (the replacement rate, 70 %) is re-sorted; changes in position size and reversals are traded in full.
The market benchmark is charged an index-fund fee instead (0.05 % a year by default).

**Abbreviations:** WML = Winners Minus Losers · bps = basis points (0.01 %) · CAGR = Compound Annual Growth
Rate · CAPM = Capital Asset Pricing Model · σ̂ = forecast volatility · β_MOM = momentum beta.

**Data:** Kenneth R. French Data Library (10 portfolios formed on prior 12-2 return, monthly and daily;
Fama/French 3 factors, monthly and daily), downloaded when the app starts and cached for 24 hours.
""")
    st.markdown("**Data source used in this session:**")
    for kname, v in sources.items():
        st.markdown(f"- {kname}: {v}")
    st.caption("References: Jegadeesh & Titman (1993); Barroso & Santa-Clara (2015); Dierkes & Krupski (2022); "
               "Mellenthin (2025), *The Momentum Strategy and Its Crashes*.")
