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

st.set_page_config(page_title="Crash-Managed Momentum", page_icon=":material/shield:", layout="wide")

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
@st.cache_data(show_spinner=False)
def build_signals(wml_d, wml_m, mkt_m, mkt_ex_d, vol_window, beta_window, bear_months):
    """All signals for month t, computed from data up to the end of month t-1.
    The result has one extra row after the last data month: the signal for NEXT month,
    which is already known today (used for the 'Position for next month' card)."""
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
    raw = pd.DataFrame({"sigma_hat": sigma_ann, "beta_mom": beta_mom, "mkt_2y": mkt_2y,
                        "bear": bear, "rebound": rebound, "crash": crash})
    raw.index = raw.index + 1                                                   # known at end of t-1 -> used in t
    full_idx = wml_m.index.append(pd.PeriodIndex([wml_m.index[-1] + 1], freq="M"))
    sig = raw.reindex(full_idx)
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


def crash_spans(flags):
    """Turn a monthly boolean series into (first month, last month) runs of consecutive True values."""
    spans, start, prev = [], None, None
    for p, f in flags.items():
        if f and start is None:
            start = p
        if not f and start is not None:
            spans.append((start, prev))
            start = None
        prev = p
    if start is not None:
        spans.append((start, prev))
    return spans


def sharpe_vs_cost(gross_ex, traded, grid_bps):
    """Annualised Sharpe ratio for every cost level at once (cost enters linearly: ex = gross - traded * c)."""
    g, k = gross_ex.values[:, None], traded.values[:, None]
    e = g - k * np.asarray(grid_bps)[None, :] / 1e4
    return e.mean(axis=0) / e.std(axis=0, ddof=1) * np.sqrt(12)


def break_even(grid_bps, sharpe, target):
    """Cost (bps) where the Sharpe curve falls to `target`, interpolated. None: never above; inf: always above."""
    above = np.asarray(sharpe) > target
    if not above[0]:
        return None
    if above.all():
        return np.inf
    j = int(np.argmin(above))                                    # first grid point at or below target
    x0, x1, y0, y1 = grid_bps[j - 1], grid_bps[j], sharpe[j - 1], sharpe[j]
    return x0 + (y0 - target) * (x1 - x0) / (y0 - y1)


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


# Design tokens: one ink colour, one accent (the product, CI), muted hues for the comparison series.
# Light and dark: each CSS colour is a light-dark(light, dark) pair, so the custom panels follow the theme
# the viewer picks in the app menu (Settings -> Theme) instantly, together with Streamlit's own widgets.
INK, MUTED = "light-dark(#111827, #E6E9EF)", "light-dark(#4B5563, #9AA4B2)"
HAIRLINE, SURFACE = "light-dark(#E5E7EB, #262D38)", "light-dark(#F7F8FA, #12161D)"
ACCENT = "light-dark(#1D3A6E, #7FA7E8)"               # CI, the product (text)
# Series colours for lines, bars and dots: mid-tones that work on both a white and a dark background.
SERIES = {"CI": "#4C7BD9", "CVOL": "#D9822B", "MOM": "#2FA394", "Market": "#8B95A3"}
FONT = "'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, sans-serif"

LOGO_SVG = ("""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
<path d="M32 4 L55 12.5 V30 C55 44.5 45.5 55 32 60 C18.5 55 9 44.5 9 30 V12.5 Z" fill="#4C7BD9"/>
<polyline points="18,41 27,32 34,37 46,24" fill="none" stroke="#FFFFFF" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
<polyline points="39,23.5 46.5,23.5 46.5,31" fill="none" stroke="#FFFFFF" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
</svg>""")
LOGO = svg_img(LOGO_SVG, 44)


def icon(body, color):
    """Small line icon in the series colour (no fills, no emoji)."""
    return svg_img(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><g fill="none" stroke="{color}" '
                   f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{body}</g></svg>', 20)


ICONS = {
    "MOM": icon('<polyline points="3,17 9,11 13,14 21,6"/><polyline points="15,6 21,6 21,12"/>', SERIES["MOM"]),
    "CVOL": icon('<path d="M2 12 C5 4 8 4 11 12 S17 20 20 12"/><line x1="2" y1="21" x2="22" y2="21"/>', SERIES["CVOL"]),
    "CI": icon('<path d="M12 3 L20 6 V12 C20 16.5 16.5 20 12 21.5 C7.5 20 4 16.5 4 12 V6 Z"/><polyline points="8.5,12 11,14.5 15.5,9.5"/>', SERIES["CI"]),
    "Market": icon('<line x1="3" y1="21" x2="21" y2="21"/><line x1="6" y1="18" x2="6" y2="11"/><line x1="12" y1="18" x2="12" y2="5"/><line x1="18" y1="18" x2="18" y2="8"/>', SERIES["Market"]),
}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
.stApp, .stApp p, .stApp label, .stApp li, .stApp td, .stApp th, .stApp button, .stApp input,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5 {{font-family: {FONT};}}
.block-container {{max-width: 1240px; padding-top: 2.2rem; padding-bottom: 3rem;}}
h5 {{font-weight: 600; letter-spacing: -0.005em;}}

/* accent colour comes from .streamlit/config.toml (primaryColor), no CSS filter hacks needed */
/* tabs: a clear bar of buttons; the open tab is filled with the accent colour */
[data-testid="stTabs"] [role="tablist"] {{gap: 0.3rem; padding: 0.3rem; margin: 1.4rem 0 0.8rem 0;
  background: light-dark(#EEF1F5, #161B22); border: 1px solid {HAIRLINE}; border-radius: 10px;}}
[data-testid="stTabs"] [role="tablist"]::after {{display: none;}}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {{display: none !important;}}
[data-testid="stTab"] {{height: auto !important; min-height: 2.6rem; padding: 0.35rem 1.05rem !important;
  border-radius: 7px; transition: background-color 120ms;}}
[data-testid="stTab"] p {{font-size: 0.96rem !important; font-weight: 500; color: light-dark(#374151, #C3CAD5);}}
[data-testid="stTab"]:hover {{background: light-dark(#E0E7F1, #1F2A3D);}}
[data-testid="stTab"][aria-selected="true"] {{background: light-dark(#1D3A6E, #7FA7E8);
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.18);}}
[data-testid="stTab"][aria-selected="true"] p {{color: light-dark(#FFFFFF, #0E1116) !important; font-weight: 600;}}
[data-testid="stTab"] .react-aria-SelectionIndicator {{display: none;}}
[data-testid="stTab"]:focus-visible, [data-testid="stTab"][data-focus-visible] {{
  outline: 2px solid light-dark(#1D3A6E, #7FA7E8); outline-offset: 2px;}}

/* header */
.hero {{display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between; gap: 0.75rem;}}
.hero-title {{font-size: 1.75rem; font-weight: 700; letter-spacing: -0.015em; line-height: 1.15; color: {INK};}}
.hero-sub {{font-size: 0.95rem; color: light-dark(#4B5563, #9AA4B2); margin-top: 0.2rem;}}
.verdict {{font-size: 1.35rem; line-height: 1.4; font-weight: 500; letter-spacing: -0.01em; color: {INK};
           max-width: 52ch; margin: 1.1rem 0 0.9rem 0;}}
.verdict b {{color: {ACCENT}; font-weight: 700;}}
.verdict-sub {{font-size: 0.86rem; line-height: 1.55; color: {MUTED}; max-width: 75ch; margin: -0.3rem 0 0.9rem 0;}}

/* KPI comparison bars (CI vs market) */
.cmp {{margin-top: 0.6rem; display: flex; flex-direction: column; gap: 0.25rem; font-size: 0.75rem; color: light-dark(#4B5563, #9AA4B2);}}
.cmp-row {{display: flex; align-items: center; gap: 0.4rem;}}
.cmp-row .who {{width: 3.2rem; flex: none;}}
.cmp-row .bar {{height: 6px; border-radius: 3px;}}

/* position-for-next-month card */
.pos {{border: 1px solid light-dark(#C9D3E6, #2B3F63); background: light-dark(#F3F6FB, #131C2B); border-radius: 10px; padding: 1rem 1.15rem;}}
.pos-head {{display: flex; justify-content: space-between; align-items: center; gap: 0.5rem;}}
.pos-title {{font-size: 0.88rem; font-weight: 600; color: {INK};}}
.badge {{font-size: 0.72rem; font-weight: 600; border-radius: 999px; padding: 0.15rem 0.6rem; white-space: nowrap;}}
.badge.off {{color: light-dark(#22543D, #7FD3A2); background: light-dark(#E3F1E8, #13291D);}} .badge.on {{color: light-dark(#8A2C2C, #F1A39C); background: light-dark(#F8E3E3, #2E1616);}}
.pos-val {{font-size: 2.5rem; font-weight: 700; color: {ACCENT}; letter-spacing: -0.02em; line-height: 1.1;
           margin: 0.5rem 0 0.1rem 0; font-variant-numeric: tabular-nums;}}
.pos-track {{height: 8px; background: light-dark(#DCE3EF, #263247); border-radius: 4px; position: relative; margin: 0.6rem 0 0.25rem 0;}}
.pos-fill {{position: absolute; top: 0; height: 8px; background: {ACCENT}; border-radius: 4px;}}
.pos-mark {{position: absolute; top: -4px; width: 2px; height: 16px; background: light-dark(#4B5563, #9AA4B2);}}
.pos-scale {{display: flex; justify-content: space-between; font-size: 0.7rem; color: light-dark(#4B5563, #9AA4B2);}}
.pos-text {{font-size: 0.8rem; line-height: 1.5; color: light-dark(#374151, #C3CAD5); margin-top: 0.6rem;}}

/* intro: what the app is about + how to use it */
.intro {{display: grid; grid-template-columns: 1.6fr 1fr; gap: 1.5rem; margin: 1.2rem 0 0.2rem 0;
         border: 1px solid {HAIRLINE}; border-radius: 10px; padding: 1.1rem 1.3rem; background: light-dark(#F7F8FA, #12161D);}}
.intro-h {{font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: {MUTED};
           margin-bottom: 0.45rem;}}
.intro p, .intro li {{font-size: 0.88rem; line-height: 1.6; color: light-dark(#374151, #C3CAD5); margin: 0 0 0.55rem 0; max-width: 70ch;}}
.intro ul {{margin: 0; padding-left: 1.1rem;}}
.intro b {{color: {INK}; font-weight: 600;}}

/* three-step explainer */
.steps {{display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.75rem; list-style: none;
         padding: 0; margin: 0.4rem 0 0 0;}}
.steps li {{border: 1px solid {HAIRLINE}; border-top: 3px solid var(--c); border-radius: 8px; padding: 0.8rem 0.95rem;
            font-size: 0.82rem; line-height: 1.5; color: light-dark(#374151, #C3CAD5);}}
.steps li b {{display: block; color: {INK}; margin-bottom: 0.2rem;}}

/* phones and narrow windows */
@media (max-width: 900px) {{
  .cards, .kpis {{grid-template-columns: repeat(2, minmax(0, 1fr));}}
  .steps, .intro {{grid-template-columns: 1fr;}}
  .verdict {{font-size: 1.15rem;}}
  table.kt {{display: block; overflow-x: auto;}}
}}
.explain {{font-size: 0.86rem; color: light-dark(#374151, #C3CAD5); line-height: 1.55; max-width: 82ch; margin: 1rem 0 1.1rem 0;}}
.explain b {{color: {INK}; font-weight: 600;}}

/* strategy cards */
.cards {{display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.75rem;}}
.card {{border: 1px solid {HAIRLINE}; border-radius: 8px; padding: 0.8rem 0.9rem 0.85rem; background: light-dark(#FFFFFF, #161B22);
        border-top: 3px solid var(--c);}}
.card.product {{background: light-dark(#F3F6FB, #131C2B);}}
.card-head {{display: flex; align-items: center; gap: 0.5rem;}}
.card-code {{font-weight: 700; font-size: 0.95rem; color: {INK}; letter-spacing: 0.01em;}}
.pill {{margin-left: auto; font-size: 0.66rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em;
        color: {ACCENT}; background: light-dark(#E8EDF5, #1A2740); border-radius: 999px; padding: 0.1rem 0.5rem;}}
.card-name {{font-size: 0.76rem; color: {MUTED}; margin: 0.15rem 0 0.4rem 0;}}
.card-text {{font-size: 0.8rem; color: light-dark(#374151, #C3CAD5); line-height: 1.45;}}

/* context strip */
.strip {{display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 1.1rem 0 0.2rem 0;}}
.chip {{font-size: 0.75rem; color: light-dark(#374151, #C3CAD5); border: 1px solid {HAIRLINE}; border-radius: 999px; padding: 0.15rem 0.6rem;
        background: light-dark(#FFFFFF, #161B22); font-variant-numeric: tabular-nums;}}
.chip.warn {{border-color: light-dark(#E7C9A5, #6B4A26); background: light-dark(#FBF5EC, #2A1F12); color: light-dark(#8A4B12, #F0B37A);}}

/* KPI tiles */
.kpis {{display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.75rem; margin: 0.9rem 0 1.4rem 0;}}
.kpi {{border: 1px solid {HAIRLINE}; border-radius: 8px; padding: 0.85rem 1rem; background: light-dark(#FFFFFF, #161B22);}}
.kpi-label {{font-size: 0.7rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.07em; color: {MUTED};}}
.kpi-value {{font-size: 1.9rem; font-weight: 600; color: {INK}; letter-spacing: -0.02em; line-height: 1.2;
             margin-top: 0.25rem; font-variant-numeric: tabular-nums;}}
.kpi-sub {{font-size: 0.78rem; color: {MUTED}; margin-top: 0.15rem; font-variant-numeric: tabular-nums;}}
.good {{color: light-dark(#22734A, #5CC08A); font-weight: 600;}} .bad {{color: light-dark(#A23B3B, #E7837B); font-weight: 600;}}

/* tables */
table.kt, table.kt tr, table.kt th, table.kt td {{border-left: none !important; border-right: none !important;
  border-top: none;}}
table.kt {{border: none !important; margin: 0.3rem 0 0.2rem 0;}}
.stApp h5 {{font-size: 1.05rem; font-weight: 600; color: {INK}; padding-top: 0.6rem;}}
table.kt {{width: 100%; border-collapse: collapse; font-size: 0.86rem; font-variant-numeric: tabular-nums;}}
table.kt th {{font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; color: {MUTED};
             text-align: right; padding: 0.55rem 0.8rem; border-bottom: 1px solid light-dark(#D1D5DB, #343C48); white-space: nowrap;}}
table.kt th:first-child, table.kt td:first-child {{text-align: left;}}
table.kt td {{padding: 0.6rem 0.8rem; border-bottom: 1px solid light-dark(#F0F1F3, #1E242D); text-align: right; color: {INK};}}
table.kt td.lab {{font-weight: 500;}}
table.kt td.lab span.ex {{display: block; font-size: 0.74rem; font-weight: 400; color: {MUTED};}}
table.kt .hl {{background: light-dark(#F3F6FB, #131C2B);}}
table.kt th.grp {{text-align: center; border-bottom: 1px solid {HAIRLINE};}}
table.kt th.sub {{font-weight: 500; text-transform: none; letter-spacing: 0; font-size: 0.74rem;}}
.dot {{display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 0.35rem; vertical-align: 1px;}}
.chart-title {{font-size: 0.95rem; font-weight: 600; color: {INK}; margin: 0.8rem 0 -0.2rem 0;}}
.small-note {{font-size: 0.76rem; color: {MUTED}; line-height: 1.5; margin-top: 0.6rem; max-width: 100ch;}}

/* sidebar */
section[data-testid="stSidebar"] {{background: {SURFACE}; border-right: 1px solid {HAIRLINE};}}
.sb-brand {{display: flex; align-items: center; gap: 0.6rem; margin: -0.6rem 0 0.5rem 0;}}
.sb-title {{font-weight: 600; font-size: 1rem; line-height: 1.2; color: {INK};}}
.sb-sub {{font-size: 0.74rem; color: {MUTED};}}
.sb-head {{font-size: 0.68rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: {MUTED};
          border-top: 1px solid {HAIRLINE}; padding-top: 0.8rem; margin: 0.7rem 0 0.3rem 0;}}
.sb-foot {{font-size: 0.72rem; color: {MUTED}; line-height: 1.45; margin-top: 0.5rem;}}
</style>""", unsafe_allow_html=True)


GRID, GRID_LINE = "rgba(128,128,128,0.16)", "rgba(128,128,128,0.45)"   # neutral: fine on light and dark


def show_fig(fig, height=None, legend_bottom=False):
    """One chart style for the whole app: quiet grid, title above the chart, legend on top."""
    title = fig.layout.title.text
    if title:
        st.markdown(f'<div class="chart-title">{title}</div>', unsafe_allow_html=True)
        fig.update_layout(title=None)
    fig.update_layout(
        font=dict(family=FONT, size=12), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", x=0, xanchor="left", y=1.02, yanchor="bottom", font=dict(size=11),
                    bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(font=dict(family=FONT, size=12)),
        margin=dict(l=10, r=10, t=56, b=10), **({"height": height} if height else {}))
    if legend_bottom:
        fig.update_layout(legend=dict(y=-0.08, yanchor="top"), margin=dict(t=60, b=40))
    fig.update_xaxes(showgrid=False, showline=True, linecolor=GRID_LINE, ticks="outside", tickcolor=GRID_LINE,
                     zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, showline=False, automargin=True)
    fig.update_annotations(font=dict(family=FONT, size=12))
    st.plotly_chart(fig, width="stretch", theme="streamlit", config={"displayModeBar": False})


# =====================================================================================
# 4. Sidebar: the main controls first, everything else under "Advanced settings"
# =====================================================================================
BASE_CASE = {   # widget key -> base-case value (used to show what the user has changed)
    "w_preset": "Full history", "w_sigma": 12, "w_cap": "1.5×", "w_crash": True, "w_tc": 25, "w_fee": 0.05,
    "w_weight": "Value-weighted", "w_repl": 70, "w_volw": 126, "w_betaw": 126, "w_bear": 24,
}
n_changed = sum(st.session_state.get(k, v) != v for k, v in BASE_CASE.items())
st.sidebar.markdown(
    f'<div class="sb-brand">{svg_img(LOGO_SVG, 30)}<div><div class="sb-title">Strategy settings</div>'
    f'<div class="sb-sub">{"Base case · nothing changed" if n_changed == 0 else f"{n_changed} setting" + ("s" if n_changed > 1 else "") + " changed from the base case"}'
    '</div></div></div>', unsafe_allow_html=True)


def sb_head(text):
    st.markdown(f'<div class="sb-head">{text}</div>', unsafe_allow_html=True)


def reset_settings():
    for key in [k for k in st.session_state if str(k).startswith("w_")]:
        del st.session_state[key]


main_box = st.sidebar.container()
adv = st.sidebar.expander("Advanced settings")
with adv:
    weighting = st.radio("Decile portfolios", ["Value-weighted", "Equal-weighted"], key="w_weight", horizontal=True,
                         help="How stocks are weighted inside the winner and loser portfolios. "
                              "The base case uses value weights.")
    replacement = st.slider("Monthly replacement rate", 30, 100, 70, 5, format="%d%%", key="w_repl",
                            help="Assumed share of each portfolio leg that is sold and replaced at the monthly "
                                 "re-sort. Used for trading costs. Base case: 70%.") / 100
    st.caption("Signal windows")
    a1, a2 = st.columns(2)
    vol_window = a1.number_input("Volatility (days)", 21, 504, 126, 21, key="w_volw",
                                 help="Trading days used to forecast momentum volatility. Base case: 126 (≈ 6 months).")
    beta_window = a2.number_input("Beta (days)", 21, 504, 126, 21, key="w_betaw",
                                  help="Trading days used to estimate the momentum beta. Base case: 126.")
    bear_months = st.number_input("Bear-market look-back (months)", 6, 60, 24, 6, key="w_bear",
                                  help="A bear market is a negative market return over this many months. Base case: 24.")
st.sidebar.button("Reset to base case", on_click=reset_settings, width="stretch", key="reset_btn",
                  disabled=n_changed == 0)
st.sidebar.markdown('<div class="sb-foot">Base case: 12% target volatility · 1.5× cap · crash indicator on · '
                    '25 bps trading cost · 0.05% market fee · value-weighted.<br><br>'
                    '<b>Light or dark:</b> open the ⋮ menu at the top right → Settings → Theme.</div>',
                    unsafe_allow_html=True)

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
first_year, last_year = 1929, int(last_month.year)
CAP_OPTIONS = ["0.5×", "1.0×", "1.5×", "2.0×", "2.5×", "3.0×", "No cap"]
with main_box:
    sb_head("Sample period")
    preset = st.segmented_control(
        "Period", ["Full history", "Since 1970", "Since 2000", "Last 10 years", "Custom"], default="Full history",
        key="w_preset", label_visibility="collapsed")
    if preset == "Custom":
        y1, y2 = st.columns(2)
        years = list(range(first_year, last_year + 1))
        y_from = y1.selectbox("From", years, index=0, key="w_from")
        y_to = y2.selectbox("To", [y for y in years if y >= y_from + 2], index=None, placeholder=str(last_year),
                            key="w_to", help="At least two years after the start.")
        y_to = y_to or last_year
        start_str, end_str = (f"{y_from}-01" if y_from > first_year else "1929-02"), (
            str(last_month) if y_to == last_year else f"{y_to}-12")
    else:
        start_str = {"Full history": "1929-02", "Since 1970": "1970-01", "Since 2000": "2000-01",
                     "Last 10 years": str(last_month - 119), None: "1929-02"}[preset]
        end_str = str(last_month)

    sb_head("Risk rules")
    sigma_target = st.slider("Target volatility (per year)", 4, 30, 12, 1, format="%d%%", key="w_sigma",
                             help="The risk level that CVOL and CI aim for: the position is scaled so that "
                                  "expected volatility is close to this number. Base case: 12%.") / 100
    cap_txt = st.select_slider("Leverage cap", CAP_OPTIONS, value="1.5×", key="w_cap",
                               help="Largest position on each side, per $1 of capital. 1.5× = at most $1.50 long "
                                    "and $1.50 short. 'No cap' lets the position grow freely. Base case: 1.5×.")
    cap = None if cap_txt == "No cap" else float(cap_txt.rstrip("×"))
    use_crash = st.toggle("Crash indicator", value=True, key="w_crash",
                          help="On: CI reverses its position when a crash is likely (rebound after a bear market). "
                               "Off: CI is identical to CVOL.")

    sb_head("Costs")
    tc_bps = st.slider("Trading cost per trade", 0, 100, 25, 1, format="%d bps", key="w_tc",
                       help="Charged on everything bought and sold, on both the long and the short side. "
                            "1 bp (basis point) = 0.01%. Base case: 25 bps.")
    market_fee = st.slider("Market index-fund fee (per year)", 0.0, 0.20, 0.05, 0.01, format="%.2f%%", key="w_fee",
                           help="Annual fee charged to the market benchmark, as if held through a low-cost index "
                                "fund (typical: 0.03–0.10%). Base case: 0.05%.")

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

COLORS = {"CI net": SERIES["CI"], "CI": "rgba(76,123,217,0.5)", "CVOL net": SERIES["CVOL"], "CVOL": "rgba(217,130,43,0.5)",
          "MOM net": SERIES["MOM"], "MOM": "rgba(47,163,148,0.5)", "Market net": SERIES["Market"],
          "Market": "rgba(139,149,163,0.55)", "T-bills": "rgba(139,149,163,0.4)"}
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
    "CI net": "CI", "CVOL net": "CVOL", "MOM net": "MOM", "Market net": "Market",
    "CI": "CI (gross)", "CVOL": "CVOL (gross)", "MOM": "MOM (gross)", "Market": "Market (gross)",
}
NAMES = {"CI": "CI (Crash-Indicator)", "CVOL": "CVOL (Constant-Volatility)", "MOM": "MOM (plain Momentum)"}

# =====================================================================================
# 6. Page
# =====================================================================================
def neg(txt):
    """Typographic minus sign for display."""
    return txt.replace("-", "−")


def money(v):
    return f"${v:,.0f}" if v >= 100 else f"${v:,.2f}"


st.markdown(
    f'<div class="hero"><div style="display:flex;align-items:center;gap:0.8rem">{LOGO}<div>'
    '<div class="hero-title">Crash-Managed Momentum</div>'
    '<div class="hero-sub">US momentum with volatility control and a crash warning, backtested against the '
    'stock market.</div></div></div><div class="strip" style="margin:0">'
    f'<span class="chip">{idx[0].strftime("%b %Y")} – {idx[-1].strftime("%b %Y")} · {len(idx) / 12:.1f} years</span>'
    f'<span class="chip">Data through {last_month.strftime("%b %Y")}</span></div></div>', unsafe_allow_html=True)

st.markdown(
    '<div class="intro"><div>'
    '<div class="intro-h">What this app is about</div>'
    '<p><b>Momentum</b> is one of the most persistent patterns in stock markets: shares that have risen most over '
    'the past year tend to keep outperforming those that have fallen most. A momentum strategy buys these '
    '“winners” and short-sells the “losers”. It has paid well over almost a century, but it suffers rare, '
    'violent <b>crashes</b>, usually when the market rebounds sharply after a bear market and yesterday\'s losers '
    'suddenly jump.</p>'
    '<p>This app tests whether two simple risk rules fix that. <b>CI</b> (Crash-Indicator momentum) keeps the '
    'strategy\'s risk near a chosen target and reverses the position when a crash warning is on. It is compared '
    'with plain momentum (MOM), the risk-targeted version without the warning (CVOL) and simply holding the US '
    'stock market, using real US data back to 1929, after trading costs.</p></div>'
    '<div><div class="intro-h">How to use it</div><ul>'
    '<li><b>Read the headline</b> below: what $1 in CI would have grown to, and how CI compares with the market.</li>'
    '<li><b>Change the rules</b> in the sidebar: sample period, risk target, leverage cap, crash warning and '
    'trading costs. Everything updates at once.</li>'
    '<li><b>Explore the tabs</b> for the full growth chart, key statistics, how each strategy did in past crashes, '
    'the position over time, the cost break-even and the method.</li>'
    '<li><b>Check next month</b> on the right: the position CI would hold now, based on the latest data.</li>'
    '</ul></div></div>', unsafe_allow_html=True)

T_all = perf_table(tot, ex, NETS + GROSS)
ci, mk = T_all["CI net"], T_all["Market net"]

# ---- the answer first: one sentence, then CI-vs-market tiles, next to next month's position ----
ci_end, mk_end = ci["Final value of $1"], mk["Final value of $1"]
ratio = ci_end / mk_end
dd_ci, dd_mk = neg(f"{ci['Max drawdown']:.0%}"), neg(f"{mk['Max drawdown']:.0%}")
if ratio >= 1.05:
    verdict = (f"After trading costs, <b>CI beat the stock market</b>: $1 grew to {money(ci_end)}, {ratio:.1f}× the "
               f"market's {money(mk_end)}, and its worst fall was {dd_ci} against the market's {dd_mk}.")
elif ratio <= 0.95:
    verdict = (f"After trading costs, <b>the stock market beat CI</b> over this period: $1 grew to {money(mk_end)} in "
               f"the market against {money(ci_end)} in CI. CI's worst fall was {dd_ci}, the market's {dd_mk}.")
else:
    verdict = (f"After trading costs, <b>CI and the stock market ended level</b>: $1 grew to about {money(ci_end)} "
               f"in both. CI's worst fall was {dd_ci}, the market's {dd_mk}.")
ci_gross = T_all["CI"]
verdict_sub = (f"Why costs matter: before costs CI earned {ci_gross['CAGR']:.1%} a year. CI trades a lot (it re-sorts "
               f"both legs every month), so {tc_bps} bps per trade cuts that to {ci['CAGR']:.1%}, against "
               f"{mk['CAGR']:.1%} for the market after its {market_fee:.2f}% fund fee.")


def kpi_cmp(label, ci_v, mk_v, fmt, tip, higher_is_better=True):
    """KPI tile: CI value large, a plain-words verdict against the market, then CI and market as two bars."""
    top = max(abs(ci_v), abs(mk_v)) or 1.0
    better = (ci_v > mk_v) if higher_is_better else (abs(ci_v) < abs(mk_v))
    same = np.isclose(ci_v, mk_v, rtol=0.01, atol=1e-4)
    rule = "higher is better" if higher_is_better else "lower is better"
    word = ('<span>Same as the market</span>' if same else
            '<span class="good">▲ Better than the market</span>' if better else
            '<span class="bad">▼ Worse than the market</span>')

    def bar(v, color):
        return (f'<span style="flex:1"><span class="bar" style="display:block;width:{max(abs(v) / top * 100, 2):.0f}%;'
                f'background:{color}"></span></span>')
    return (f'<div class="kpi" title="{tip}"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{neg(fmt.format(ci_v))}</div>'
            f'<div class="kpi-sub">{word} · {rule}</div><div class="cmp">'
            f'<div class="cmp-row"><span class="who">CI</span>{bar(ci_v, SERIES["CI"])}<span style="width:3.6rem"></span></div>'
            f'<div class="cmp-row"><span class="who">Market</span>{bar(mk_v, SERIES["Market"])}'
            f'<span style="width:3.6rem;text-align:right">{neg(fmt.format(mk_v))}</span></div></div></div>')


def kpi(label, value, sub, tip):
    return (f'<div class="kpi" title="{tip}"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>')


def position_card():
    """CI's position for the month after the last data month: the strategy's actual output today."""
    nxt = sig.index[-1]
    s_ = sig.loc[nxt]
    w_ = float(make_weights(sig, pd.PeriodIndex([nxt]), sigma_target, cap, use_crash).loc[nxt, "CI"])
    crash_on = bool(use_crash and s_["crash"])
    raw = sigma_target / s_["sigma_hat"]
    if cap is not None and raw > cap:
        size = f"so the position is held at the {cap:.1f}× cap"
    elif raw < 1:
        size = f"so the position is cut to {raw:.2f}× normal size"
    else:
        size = f"so the position is raised to {raw:.2f}× normal size"
    vol_txt = (f"Momentum risk is running at <b>{s_['sigma_hat']:.0%} a year</b> against the {sigma_target:.0%} "
               f"target, {size}.")
    m2 = neg(f"{s_['mkt_2y']:+.0%}")
    if not use_crash:
        crash_txt = "The crash indicator is switched off, so CI is the same as CVOL."
    elif crash_on:
        crash_txt = ("<b>Crash warning on:</b> the market is rebounding after a bear market and momentum's beta is "
                     "negative, so CI is reversed.")
    elif s_["bear"]:
        crash_txt = f"Bear market (market {m2} over {int(bear_months)} months), but no crash signal this month."
    else:
        crash_txt = f"No bear market (market {m2} over {int(bear_months)} months), so no reversal."
    top = cap if cap is not None else max(2.0, abs(w_) * 1.1)
    mark = (f'<div class="pos-mark" style="left:{1 / top * 100:.1f}%"></div>' if top >= 1 else "")
    side = "long winners / short losers" if w_ >= 0 else "short winners / long losers"
    badge = '<span class="badge on">Crash warning on</span>' if crash_on else '<span class="badge off">Crash warning off</span>'
    return (f'<div class="pos"><div class="pos-head"><span class="pos-title">CI position for {nxt.strftime("%B %Y")}'
            f'</span>{badge}</div><div class="pos-val">{abs(w_):.2f}×</div>'
            f'<div style="font-size:0.8rem;color:light-dark(#374151, #C3CAD5)">{side}</div>'
            f'<div class="pos-track"><div class="pos-fill" style="width:{min(abs(w_) / top, 1) * 100:.1f}%"></div>{mark}</div>'
            f'<div class="pos-scale"><span>0</span><span>1.0× = plain momentum</span>'
            f'<span>{"cap " + f"{cap:.1f}×" if cap is not None else f"{top:.1f}×"}</span></div>'
            f'<div class="pos-text">{vol_txt} {crash_txt}</div>'
            f'<div class="pos-text" style="color:light-dark(#4B5563, #9AA4B2);margin-top:0.4rem">Uses data through '
            f'{last_month.strftime("%b %Y")}, whatever sample period is selected.</div></div>')


left, right = st.columns([2.7, 1], gap="large")
with left:
    st.markdown(f'<div class="verdict">{verdict}</div><div class="verdict-sub">{verdict_sub}</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="kpis" style="margin-bottom:0.6rem">'
                + kpi_cmp("Return per year", ci["CAGR"], mk["CAGR"], "{:.1%}",
                          "CAGR (Compound Annual Growth Rate), after costs.")
                + kpi_cmp("Sharpe ratio", ci["Sharpe ratio"], mk["Sharpe ratio"], "{:.2f}",
                          "Return above cash per unit of risk. Higher is better.")
                + kpi_cmp("Volatility", ci["Ann. volatility"], mk["Ann. volatility"], "{:.1%}",
                          "How much returns swing per year. Lower is calmer.", higher_is_better=False)
                + kpi_cmp("Worst fall", ci["Max drawdown"], mk["Max drawdown"], "{:.1%}",
                          "Max drawdown: the largest drop from a peak to a later low.", higher_is_better=False)
                + '</div>', unsafe_allow_html=True)
with right:
    st.markdown(position_card(), unsafe_allow_html=True)

chips = ["All results after costs", f"Trading cost {tc_bps} bps per trade", f"Market fee {market_fee:.2f}% a year",
         f"Target volatility {sigma_target:.0%}", "No leverage cap" if cap is None else f"Leverage cap {cap:.1f}×"]
st.markdown('<div class="strip" style="margin:0.4rem 0 0.6rem 0">'
            + "".join(f'<span class="chip">{c}</span>' for c in chips)
            + ('' if use_crash else '<span class="chip warn">Crash indicator off: CI = CVOL</span>') + '</div>',
            unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["Growth of $1", "Key numbers", "Crash test", "Position & signals", "Cost check", "Method & data"])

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
            line=dict(color=COLORS[s], width=2.6 if s == "CI net" else 1.4, dash=DASH.get(s, "solid")),
            hovertemplate="%{x|%b %Y}: $%{y:,.2f}<extra>" + s + "</extra>"))
        fig.add_trace(go.Scatter(   # end-of-line label: the final value, next to the line
            x=[c.index[-1].to_timestamp(how="end")], y=[c.iloc[-1]], mode="markers+text", showlegend=False,
            text=[f"  {SHORT.get(s, s)} {money(c.iloc[-1])}"], textposition="middle right", hoverinfo="skip",
            marker=dict(color=COLORS[s], size=7 if s == "CI net" else 5),
            textfont=dict(color=COLORS[s], size=12 if s == "CI net" else 11)))
    fig.update_xaxes(range=[c.index[0].to_timestamp(), c.index[-1].to_timestamp() + pd.DateOffset(years=max(2, len(idx) // 120))]
                     if chosen else None)
    fig.update_layout(title=f"What $1 invested in {idx[0].strftime('%B %Y')} would be worth", yaxis_type="log" if log else "linear",
                      yaxis_title="Value of $1", hovermode="x unified")
    fig.update_yaxes(tickprefix="$", **({"dtick": 1, "tickformat": "~s"} if log else {"tickformat": ",.0f"}))
    show_fig(fig, 520)

    with st.expander("Show drawdowns (falls from previous peak)"):
        dd = go.Figure()
        for s in [x for x in chosen if x != "T-bills"]:
            w_ = cum(tot[s])
            d = w_ / w_.cummax() - 1
            dd.add_trace(go.Scatter(x=d.index.to_timestamp(how="end"), y=d.values * 100,
                                    name=f"{LABELS[s]}: max {d.min():.0%}",
                                    line=dict(color=COLORS[s], width=1.8 if s == "CI net" else 1.2,
                                              dash=DASH.get(s, "solid"))))
        dd.update_layout(yaxis_title="Fall from previous peak", hovermode="x unified")
        dd.update_yaxes(ticksuffix="%")
        show_fig(dd, 360)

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
    """Key measures as an HTML table: one row per measure, CI column highlighted."""
    head = "".join(f'<th class="{"hl" if c.startswith("CI") else ""}"><span class="dot" '
                   f'style="background:{COLORS[c]}"></span>{SHORT[c]}</th>' for c in cols)
    body = ""
    for m, (lab, expl, f) in KEY_ROWS.items():
        cells = "".join(f'<td class="{"hl" if c.startswith("CI") else ""}">{f.format(T.loc[m, c])}</td>' for c in cols)
        body += f'<tr><td class="lab">{lab}<span class="ex">{expl}</span></td>{cells}</tr>'
    return f'<table class="kt"><thead><tr><th>Measure</th>{head}</tr></thead><tbody>{body}</tbody></table>'


with tab2:
    st.markdown("##### Key numbers after costs")
    st.markdown(key_table(T_all, NETS), unsafe_allow_html=True)
    st.markdown('<div class="small-note">CI = Crash-Indicator momentum · CVOL = Constant-Volatility momentum · '
                'MOM = plain Momentum · Market = US stock index fund. Strategies after '
                f'{tc_bps} bps trading costs; market after a {FEE_TXT}. Alpha and beta from a CAPM (Capital Asset '
                'Pricing Model) regression on the market.</div>', unsafe_allow_html=True)
    if st.toggle("Also show results before costs (gross)"):
        st.markdown(key_table(T_all, GROSS), unsafe_allow_html=True)
    with st.expander("Full statistics table (all measures)"):
        st.dataframe(show(T_all), width="stretch")
    st.download_button(
        "Download monthly backtest (CSV)",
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
        fig.update_layout(title="Growth of $1 in each period, after costs")
        show_fig(fig, 440, legend_bottom=True)
        ptitles = [t for _, _, t in periods]
        measures = ["Total return", "Worst month", "Max drawdown"]
        h1 = "".join(f'<th class="grp" colspan="3">{t}</th>' for t in ptitles)
        h2 = "".join(f'<th class="sub">{m}</th>' for _ in ptitles for m in measures)
        rows = "".join(
            f'<tr><td class="lab"><span class="dot" style="background:{COLORS[s]}"></span>{SHORT[s]}</td>'
            + "".join(f'<td class="{"hl" if s == "CI net" else ""}">{crash_rows[SHORT[s]][(t, m)]}</td>'
                      for t in ptitles for m in measures) + '</tr>' for s in NETS)
        st.markdown(f'<table class="kt"><thead><tr><th></th>{h1}</tr><tr><th>Strategy</th>{h2}</tr></thead>'
                    f'<tbody>{rows}</tbody></table>', unsafe_allow_html=True)
        st.caption("After costs. Max drawdown = largest fall from a peak within the period.")

    with st.expander("The ten worst months for plain momentum, and what the strategies did"):
        worst = tot["MOM"].nsmallest(10).index
        T4 = pd.DataFrame({
            "MOM": tot.loc[worst, "MOM net"], "CVOL": tot.loc[worst, "CVOL net"], "CI": tot.loc[worst, "CI net"],
            "Market": mkt_m.loc[worst], "Crash warning on?": np.where(sig.loc[worst, "crash"] & use_crash, "yes", "no"),
            "CI position": W.loc[worst, "CI"],
        })
        T4.index = T4.index.astype(str)
        n_on = int((T4["Crash warning on?"] == "yes").sum())
        if use_crash and n_on:
            st.markdown(f"In **{n_on} of these 10 months** the crash warning was on and CI held a reversed position; "
                        "in the others, volatility scaling had already shrunk the position.")
        st.dataframe(T4.style.format({c: "{:.1%}" for c in ["MOM", "CVOL", "CI", "Market"]}
                                     | {"CI position": "{:+.2f}"}), width="stretch")
        st.caption("Returns after costs. CI position = weight on WML; negative means the position was reversed.")

# ---------------- Tab 4: exposure and signals ----------------
with tab4:
    t = W.index.to_timestamp()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.08,
                        subplot_titles=["Position size on WML (shaded months: crash warning on, CI reversed)",
                                        "Forecast momentum risk (volatility per year)"])
    if use_crash:
        for a_, b_ in crash_spans(sig.loc[idx, "crash"]):   # one shaded band per run of warning months
            fig.add_vrect(x0=a_.to_timestamp(), x1=b_.to_timestamp(how="end"), fillcolor=SERIES["CI"], opacity=0.16,
                          line_width=0, row="all", col=1)
    fig.add_trace(go.Scatter(x=t, y=W["CI"], name="CI position", line=dict(color=COLORS["CI net"], width=1.3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=W["CVOL"], name="CVOL position", line=dict(color=COLORS["CVOL"], width=1, dash="dot")),
                  row=1, col=1)
    fig.add_hline(y=1, line=dict(color=GRID_LINE, dash="dash", width=1), row=1, col=1)
    fig.add_hline(y=0, line=dict(color=GRID_LINE, width=1), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=sig.loc[idx, "sigma_hat"], name="Forecast volatility", line=dict(color=SERIES["Market"], width=1)),
                  row=2, col=1)
    show_fig(fig, 600, legend_bottom=True)

    a = W["CI"].abs()
    st.markdown('<div class="kpis">'
                + kpi("Average position |w|", f"{a.mean():.2f}", "per $1 of capital, each side", "")
                + kpi("Largest position |w|", f"{a.max():.2f}", f"gross exposure {2 * a.max():.0%}", "")
                + kpi("Months at the cap", "–" if cap is None else f"{int((a >= cap - 1e-9).sum())}",
                      "no cap set" if cap is None else f"cap {cap:.1f}×", "")
                + kpi(f"Crash warning, {idx[-1]}", "On" if (use_crash and sig.loc[idx[-1], "crash"]) else "Off",
                      "latest month in the sample", "")
                + '</div>', unsafe_allow_html=True)
    st.caption("A position of 1 means $1 long winners and $1 short losers per $1 of capital (same as MOM). "
               "The dashed line marks 1.")

# ---------------- Tab 5: cost sensitivity ----------------
with tab5:
    st.markdown("##### How high can trading costs go before CI stops beating the market?")
    grid = np.arange(0, 101, 1)
    curves = {s: sharpe_vs_cost(ex_g[s], traded[s], grid) for s in ["CI", "CVOL", "MOM"]}
    mkt_sr = T_all.loc["Sharpe ratio", "Market net"]
    fig = go.Figure()
    for s, v in curves.items():
        fig.add_trace(go.Scatter(x=grid, y=v, name=NAMES[s], line=dict(color=COLORS[f"{s} net"], width=2.4 if s == "CI" else 1.6)))
    fig.add_hline(y=mkt_sr, line=dict(color=COLORS["Market net"], dash="dash", width=1.2),
                  annotation_text=f"Market Sharpe {mkt_sr:.2f}", annotation_position="top right")
    fig.add_vline(x=tc_bps, line=dict(color=GRID_LINE, dash="dot", width=1), annotation_text=f"your setting: {tc_bps} bps")
    fig.update_layout(xaxis_title="Trading cost (bps per trade, 1 bp = 0.01 %)", yaxis_title="Sharpe ratio")
    show_fig(fig, 430)
    be = break_even(grid, curves["CI"], mkt_sr)
    if be is None:
        st.info("In this sample, CI does not beat the market's Sharpe ratio even with zero trading costs.")
    elif np.isinf(be):
        st.success(f"CI beats the market's Sharpe ratio at every cost up to {grid.max()} bps.")
    else:
        st.success(f"**Break-even:** CI beats the market's Sharpe ratio as long as trading costs stay below about "
                   f"**{be:.0f} bps** per trade (your setting: {tc_bps} bps).")

# ---------------- Tab 6: method and data ----------------
with tab6:
    st.markdown(r"""
**Strategies** (each month's position uses only data available at the end of the previous month)

| Code | Full name | Rule |
|---|---|---|
| **MOM** | Momentum | $w_t = 1$: long winner decile (Hi PRIOR), short loser decile (Lo PRIOR) |
| **CVOL** | Constant-Volatility momentum | $w_t = \sigma_{target}/\hat\sigma_t$, with $\hat\sigma$ from the last @VOLW@ daily WML returns |
| **CI** | Crash-Indicator momentum | as CVOL, but $w_t = -\sigma_{target}/\hat\sigma_t$ when the crash indicator is on |

**Crash indicator:** bear market (market return over the last @BEAR@ months < 0) **and** a positive market return
last month (rebound) **and** a negative momentum beta (β_MOM, from the last @BETAW@ daily returns).

**Returns:** capital is held in T-bills (one-month US Treasury bills) and the long-short position is added:
$R_t = R_{f,t} + w_t\,WML_t$. The leverage cap limits $|w|$, the size of each leg.

**Trading costs:** charged per trade on everything bought and sold, on **both legs**. Each month a share of each
leg (the replacement rate, @REPL@) is re-sorted; changes in position size and reversals are traded in full.
The market benchmark is charged an index-fund fee instead (@FEE@ a year in this run; 0.05 % in the base case).

**Abbreviations:** WML = Winners Minus Losers · bps = basis points (0.01 %) · CAGR = Compound Annual Growth
Rate · CAPM = Capital Asset Pricing Model · σ̂ = forecast volatility · β_MOM = momentum beta.

**Data:** Kenneth R. French Data Library (10 portfolios formed on prior 12-2 return, monthly and daily;
Fama/French 3 factors, monthly and daily), downloaded when the app starts and cached for 24 hours.
""".replace("@VOLW@", str(int(vol_window))).replace("@BEAR@", str(int(bear_months)))
                .replace("@BETAW@", str(int(beta_window))).replace("@REPL@", f"{replacement:.0%}")
                .replace("@FEE@", f"{market_fee:.2f} %"))
    st.markdown("**Data source used in this session:**")
    for kname, v in sources.items():
        st.markdown(f"- {kname}: {v}")
    st.caption("References: Jegadeesh & Titman (1993); Barroso & Santa-Clara (2015); Dierkes & Krupski (2022).")

# ---------------- Below the tabs: the strategies in three rules ----------------
st.markdown(
    '<h5 style="margin-top:1.6rem">How CI works, in three rules</h5><ol class="steps">'
    f'<li style="--c:{SERIES["MOM"]}"><b>1 · Ride the winners</b>Each month buy the top 10% of US stocks by past-year '
    'return and short the bottom 10% (WML, Winners Minus Losers). That alone is MOM.</li>'
    f'<li style="--c:{SERIES["CVOL"]}"><b>2 · Keep risk steady</b>Shrink the position when momentum has been volatile '
    'and grow it when calm, aiming at the target volatility. That is CVOL.</li>'
    f'<li style="--c:{SERIES["CI"]}"><b>3 · Flip on a crash warning</b>After a bear market, when the market bounces '
    "and momentum's beta is negative, reverse the position. That is CI.</li></ol>"
    '<div class="small-note">Benchmark: the whole US stock market held through a low-cost index fund. '
    'Data: Kenneth R. French Data Library. Every signal uses only data known at the end of the previous month.</div>',
    unsafe_allow_html=True)
