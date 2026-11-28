"""
Crash-Managed US Momentum — Streamlit app
Reproduces the backtest, tables and figures of the notebook
`Group_S_Momentum_Strategy_Final.ipynb` / the investor prospectus
"Crash-Managed US Momentum".

Run with:  streamlit run app.py
"""

import io
import re
import zipfile
import warnings

import numpy as np
import pandas as pd
import requests
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Crash-Managed US Momentum", layout="wide", page_icon="📈")

# ============================================================================
# 0. Constants / defaults (same as the notebook)
# ============================================================================
DEFAULT_START = "1929-02-01"
DEFAULT_END = "2026-09-30"

COLORS = {
    "CI net": "#1F3864", "CI": "#257de0", "CVOL": "#f47230",
    "MOM": "#00b894", "Market": "#666666", "T-bills": "#b0b0b0",
}

BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "mom_m": "10_Portfolios_Prior_12_2_CSV.zip",
    "mom_d": "10_Portfolios_Prior_12_2_Daily_CSV.zip",
    "ff_m": "F-F_Research_Data_Factors_CSV.zip",
    "ff_d": "F-F_Research_Data_Factors_daily_CSV.zip",
}
PDR_NAMES = {
    "mom_m": "10_Portfolios_Prior_12_2", "mom_d": "10_Portfolios_Prior_12_2_Daily",
    "ff_m": "F-F_Research_Data_Factors", "ff_d": "F-F_Research_Data_Factors_daily",
}

# ============================================================================
# 1. Data loading (pandas-datareader primary, direct HTTP fallback)
# ============================================================================
def fetch_french(fname, block=0, pct=True):
    """Download a French-library zip and return the requested data block as a DataFrame (in decimals)."""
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


def _load(key, end_date, block=0):
    """Primary route: pandas-datareader API. Fallback: direct HTTP download of the same file."""
    daily = key.endswith("_d")
    source = None
    try:
        import pandas_datareader.data as web
        df = web.DataReader(PDR_NAMES[key], "famafrench", start="1926-01-01", end=end_date)[block].copy()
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
        source = "pandas-datareader API"
    except Exception as err:
        df = fetch_french(FILES[key], block)
        source = f"direct HTTP download (pandas-datareader unavailable: {type(err).__name__})"
    end = pd.Timestamp(end_date) if daily else pd.Period(end_date, "M")
    return df.loc[:end], source


@st.cache_data(show_spinner=False, ttl=60 * 60 * 24)
def load_all_data(end_date, weighting):
    """Load the four French-library datasets needed for the backtest."""
    blk = 0 if weighting == "value" else 1
    sources = {}
    mom_m, sources["mom_m"] = _load("mom_m", end_date, blk)
    mom_d, sources["mom_d"] = _load("mom_d", end_date, blk)
    ff_m, sources["ff_m"] = _load("ff_m", end_date, 0)
    ff_d, sources["ff_d"] = _load("ff_d", end_date, 0)
    return mom_m, mom_d, ff_m, ff_d, sources


@st.cache_data(show_spinner=False, ttl=60 * 60 * 24)
def load_holdings(end_date):
    n_firms = fetch_french(FILES["mom_m"], 2, pct=False)
    avg_size = fetch_french(FILES["mom_m"], 3, pct=False)
    end = pd.Period(end_date, "M")
    return n_firms.loc[:end], avg_size.loc[:end]


# ============================================================================
# 2. Strategy construction (signals, weights, backtest) — identical logic
#    to the notebook, parameterised by the sidebar controls.
# ============================================================================
def build_signals(wml_d, wml_m, mkt_m, mkt_ex_d, vol_window, beta_window, bear_months):
    mkt_ex = mkt_ex_d.reindex(wml_d.index)
    var_d = (wml_d ** 2).rolling(vol_window).sum() * 21 / vol_window
    beta_d = wml_d.rolling(beta_window).cov(mkt_ex) / mkt_ex.rolling(beta_window).var()
    month_end = lambda s: s.groupby(s.index.to_period("M")).last()
    sigma_ann = np.sqrt(month_end(var_d) * 12)
    beta_mom = month_end(beta_d)
    mkt_2y = (1 + mkt_m).rolling(bear_months).apply(np.prod, raw=True) - 1
    bear = (mkt_2y < 0)
    rebound = bear & (mkt_m > 0)
    crash = rebound & (beta_mom.reindex(mkt_m.index) < 0)
    sig = pd.DataFrame({
        "sigma_hat": sigma_ann.shift(1), "beta_mom": beta_mom.shift(1), "mkt_2y": mkt_2y.shift(1),
        "bear": bear.shift(1), "rebound": rebound.shift(1), "crash": crash.shift(1),
    }).reindex(wml_m.index)
    sig[["bear", "rebound", "crash"]] = sig[["bear", "rebound", "crash"]].astype("boolean").fillna(False).astype(bool)
    return sig


def make_weights(sig, idx, sigma_target, cap):
    scale = sigma_target / sig.loc[idx, "sigma_hat"]
    if cap is not None:
        scale = scale.clip(upper=cap)
    return pd.DataFrame({
        "MOM": 1.0, "CVOL": scale,
        "CI": np.where(sig.loc[idx, "crash"], -scale, scale),
    }, index=idx)


def turnover(w, replacement):
    prev = w.shift(1).fillna(0.0)
    same_side = np.sign(w) == np.sign(prev)
    kept = pd.Series(np.where(same_side, np.minimum(w.abs(), prev.abs()), 0.0), index=w.index)
    one_leg = w.abs() + prev.abs() - 2 * kept * (1 - replacement)
    return 2 * one_leg


def backtest(W, wml_m, rf_m, tc_bps=0.0, wml=None, replacement=0.70):
    wml = (wml_m if wml is None else wml).loc[W.index]
    gross = W.mul(wml, axis=0)
    traded = W.apply(lambda w: turnover(w, replacement))
    cost = traded * tc_bps / 1e4
    ex = gross - cost
    total = ex.add(rf_m.loc[W.index], axis=0)
    return ex, total, traded


def cum(r):
    c = (1 + r).cumprod()
    return pd.concat([pd.Series({r.index[0] - 1: 1.0}), c])


def capm(y, x):
    X = np.column_stack([np.ones(len(x)), x.values])
    b, *_ = np.linalg.lstsq(X, y.values, rcond=None)
    resid = y.values - X @ b
    s2 = resid @ resid / (len(y) - 2)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return b[0], b[1], b[0] / se[0], resid


def perf_table(tot, ex, cols):
    rows = {}
    mkt_ex = ex["Market"]
    mkt_tot = tot["Market"]
    for s in cols:
        r, e = tot[s].dropna(), ex[s].dropna()
        a, b, ta, res = capm(e, mkt_ex.loc[e.index])
        wealth = (1 + r).cumprod()
        rows[s] = {
            "Ann. average return": r.mean() * 12,
            "CAGR": wealth.iloc[-1] ** (12 / len(r)) - 1,
            "Ann. volatility": r.std() * np.sqrt(12),
            "Sharpe ratio": e.mean() / e.std() * np.sqrt(12),
            "Alpha (ann.)": a * 12 if s != "Market" else 0.0,
            "t(alpha)": ta if s != "Market" else np.nan,
            "Beta": b,
            "Information ratio": (a * 12) / (res.std(ddof=1) * np.sqrt(12)) if s != "Market" else np.nan,
            "Information ratio vs market": ((r - mkt_tot.loc[r.index]).mean() * 12 /
                                             ((r - mkt_tot.loc[r.index]).std() * np.sqrt(12))) if s != "Market" else np.nan,
            "Skewness": r.skew(),
            "Excess kurtosis": r.kurt(),
            "Worst month": r.min(),
            "Best month": r.max(),
            "Max drawdown": (wealth / wealth.cummax() - 1).min(),
            "Final value of $1": wealth.iloc[-1],
        }
    return pd.DataFrame(rows)


PCT_ROWS = ["Ann. average return", "CAGR", "Ann. volatility", "Alpha (ann.)", "Worst month", "Best month", "Max drawdown"]


def fmt_table(tbl):
    out = tbl.copy().astype(object)
    for rname in out.index:
        for c in out.columns:
            v = tbl.loc[rname, c]
            if pd.isna(v):
                out.loc[rname, c] = "–"
            elif rname in PCT_ROWS:
                out.loc[rname, c] = f"{v:.2%}"
            elif rname == "Final value of $1":
                out.loc[rname, c] = f"{v:,.0f}"
            else:
                out.loc[rname, c] = f"{v:.2f}"
    return out


def style_axes(ax):
    ax.grid(alpha=0.25, lw=0.6)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)


# ============================================================================
# 3. Sidebar — user controls
# ============================================================================
st.sidebar.title("📈 Strategy settings")

st.sidebar.markdown("**Backtest period**")
start_date = st.sidebar.text_input("Start date (YYYY-MM-DD)", DEFAULT_START)
end_date = st.sidebar.text_input("End date (YYYY-MM-DD)", DEFAULT_END)

st.sidebar.markdown("**Strategy assumptions**")
sigma_target_pct = st.sidebar.slider("Target volatility (annualised, %)", 4.0, 24.0, 12.0, 0.5)
vol_window = st.sidebar.slider("Volatility-forecast window (trading days)", 42, 252, 126, 21)
beta_window = st.sidebar.slider("Momentum-beta window (trading days)", 42, 252, 126, 21)
bear_months = st.sidebar.slider("Bear-market look-back (months)", 6, 36, 24, 1)
max_leverage = st.sidebar.slider("Maximum momentum exposure |w| (cap)", 0.5, 3.0, 1.5, 0.1)
weighting = st.sidebar.radio("Decile weighting", ["value", "equal"], index=0,
                              format_func=lambda x: "Value-weighted" if x == "value" else "Equal-weighted")

st.sidebar.markdown("**Trading costs**")
tc_base_bps = st.sidebar.slider("Base-case trading cost (bps, one-way)", 0, 100, 25, 5)
replacement_rate_pct = st.sidebar.slider("Monthly replacement rate (%)", 10, 100, 70, 5)

st.sidebar.markdown("**Diversification mix (Section 9)**")
mix_weights_input = st.sidebar.text_input("CI allocation weights (comma-separated, %)", "0, 20, 30")

st.sidebar.markdown("---")
if st.sidebar.button("🔄 Re-download data", type="primary", use_container_width=True):
    st.cache_data.clear()
    st.rerun()
st.sidebar.caption(
    "Changing any setting above re-runs the backtest instantly; data is cached for 24 hours. "
    "Use the button to pull fresh data from the French library."
)

SIGMA_TARGET = sigma_target_pct / 100.0
REPLACEMENT_RATE = replacement_rate_pct / 100.0
try:
    MIX_WEIGHTS = [0.0] + [float(x.strip()) / 100.0 for x in mix_weights_input.split(",") if x.strip()]
    MIX_WEIGHTS = sorted(set(MIX_WEIGHTS))
except Exception:
    MIX_WEIGHTS = [0.0, 0.2, 0.3]

# ============================================================================
# 4. Header
# ============================================================================
st.title("Crash-Managed US Momentum")
st.caption(
    "A dollar-neutral, low-beta US equity momentum strategy with volatility scaling and a crash indicator — "
    "interactive backtest, based on the Kenneth R. French Data Library."
)

# ============================================================================
# 5. Load data & run backtest
# ============================================================================
with st.spinner("Loading Kenneth R. French Data Library data…"):
    try:
        mom_m, mom_d, ff_m, ff_d, sources = load_all_data(end_date, weighting)
    except Exception as e:
        st.error(
            "Could not download data from the Kenneth R. French Data Library. "
            f"Details: {e}\n\nCheck your internet connection / that `pandas-datareader` or `requests` "
            "can reach mba.tuck.dartmouth.edu, then click 'Run / refresh backtest' again."
        )
        st.stop()

with st.expander("Data sources used"):
    for k, v in sources.items():
        st.write(f"**{k}**: {v}")
    for name, df in [("Momentum deciles, monthly", mom_m), ("Momentum deciles, daily", mom_d),
                      ("FF3 factors, monthly", ff_m), ("FF3 factors, daily", ff_d)]:
        st.write(f"{name}: {str(df.index[0])[:10]} → {str(df.index[-1])[:10]} ({len(df):,} rows)")

lo, hi = mom_m.columns[0], mom_m.columns[-1]
wml_m = (mom_m[hi] - mom_m[lo]).rename("WML")
wml_d = (mom_d[mom_d.columns[-1]] - mom_d[mom_d.columns[0]]).rename("WML")
rf_m = ff_m["RF"]
mkt_m = (ff_m["Mkt-RF"] + ff_m["RF"]).rename("Market")
mkt_ex_m = ff_m["Mkt-RF"]
mkt_ex_d = ff_d["Mkt-RF"].reindex(wml_d.index)

sig = build_signals(wml_d, wml_m, mkt_m, mkt_ex_d, vol_window, beta_window, bear_months)

try:
    start, end = pd.Period(start_date, "M"), pd.Period(end_date, "M")
except Exception:
    st.error("Start/end date must be in YYYY-MM-DD format.")
    st.stop()
end = min(end, wml_m.index[-1], mkt_m.index[-1])
idx = wml_m.loc[start:end].index

W = make_weights(sig, idx, SIGMA_TARGET, max_leverage)
if not W.notna().all().all():
    st.warning("Signals are missing at the start of the sample — choose a later start date (the first ~2 years "
               "are needed to compute the risk forecast and bear-market indicator).")
    W = W.dropna()
    idx = W.index

ex, tot, traded = backtest(W, wml_m, rf_m, 0.0, replacement=REPLACEMENT_RATE)
ex_net, tot_net, _ = backtest(W, wml_m, rf_m, tc_base_bps, replacement=REPLACEMENT_RATE)
ex["CI net"], tot["CI net"] = ex_net["CI"], tot_net["CI"]
tot["Market"] = mkt_m.loc[idx]
ex["Market"] = mkt_ex_m.loc[idx]
tot["T-bills"] = rf_m.loc[idx]
STRATS = ["CI net", "CI", "CVOL", "MOM", "Market"]
W_unc = make_weights(sig, idx, SIGMA_TARGET, None)

# ============================================================================
# 6. At-a-glance metrics
# ============================================================================
st.subheader("1. The strategy at a glance")
T1 = perf_table(tot, ex, STRATS)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("CI net — ann. return", f"{T1.loc['Ann. average return', 'CI net']:.2%}")
c2.metric("CI net — volatility", f"{T1.loc['Ann. volatility', 'CI net']:.2%}")
c3.metric("CI net — Sharpe ratio", f"{T1.loc['Sharpe ratio', 'CI net']:.2f}")
c4.metric("CI net — beta", f"{T1.loc['Beta', 'CI net']:.2f}")
c5.metric("CI net — max drawdown", f"{T1.loc['Max drawdown', 'CI net']:.1%}")

st.caption(
    f"Backtest sample: {idx[0]} to {idx[-1]} ({len(idx)} months, {len(idx)/12:.1f} years). "
    f"Crash indicator on in {int(sig.loc[idx, 'crash'].sum())} months "
    f"({sig.loc[idx, 'crash'].mean():.1%}). Momentum exposure of CI: average "
    f"{W['CI'].abs().mean():.2f}, maximum {W['CI'].abs().max():.2f} "
    f"(uncapped maximum would be {W_unc['CI'].abs().max():.2f}); "
    f"gross equity exposure averaged {2*W['CI'].abs().mean():.0%}, maximum {2*W['CI'].abs().max():.0%}."
)

# ============================================================================
# 7. Figure 1 — cumulative performance
# ============================================================================
st.subheader("2. Historical performance")


def plot_cum(ax, data, title, log=False, series=None):
    for s in (series or STRATS):
        c = cum(data[s])
        ax.plot(c.index.to_timestamp(how="end"), c.values,
                lw=2.2 if s == "CI net" else (1.6 if s in ("Market", "T-bills") else 1.4),
                ls="--" if s in ("Market", "T-bills") else "-", color=COLORS[s], label=s)
    ax.set_title(title, fontsize=11, loc="left")
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    style_axes(ax)
    ax.set_ylabel("Value of $1 invested")


fig1, ax1 = plt.subplots(figsize=(11, 5.5))
plot_cum(ax1, tot.loc[idx], f"Figure 1 – Cumulative total return, {idx[0]} to {idx[-1]} (log scale)",
         log=True, series=STRATS + ["T-bills"])
ax1.legend(frameon=False, ncol=6, loc="upper left", fontsize=9)
st.pyplot(fig1)
plt.close(fig1)

st.caption("Terminal value of $1: " +
           ", ".join(f"{s}: ${float(cum(tot[s]).iloc[-1]):,.2f}" for s in STRATS + ["T-bills"]))

st.markdown("**Table 1 — Performance measures**")
st.caption(f"CI net: after {tc_base_bps} bps one-way trading costs on both legs; all other columns gross of costs.")
st.dataframe(fmt_table(T1), use_container_width=True)
st.download_button("⬇️ Download Table 1 (CSV)", T1.to_csv().encode(), "table1_performance.csv", "text/csv")

# ============================================================================
# 8. Figure 2 — crash periods
# ============================================================================
st.subheader("3. Behaviour in crash periods")
periods = [
    ("1930-01", "1939-12", "Panel A: 1930s"),
    ("2000-01", "2009-12", "Panel B: 2000s"),
    (max("2019-01", str(idx[0])), str(idx[-1]), f"Panel C: 2019–{idx[-1]}"),
]
fig2, axes2 = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, (a, b, t) in zip(axes2, periods):
    sub = tot.loc[a:b]
    if len(sub) >= 2:
        plot_cum(ax, sub, t)
    else:
        ax.set_title(t, fontsize=11, loc="left")
        ax.text(0.5, 0.5, "No data in range", ha="center", va="center", transform=ax.transAxes)
axes2[0].legend(frameon=False, fontsize=9)
fig2.suptitle("Figure 2 – Cumulative total return during the main momentum-crash periods (each panel starts at 1)",
              x=0.01, ha="left")
st.pyplot(fig2)
plt.close(fig2)

crash_rows = []
for a, b, t in periods:
    sub_tot, sub_ex = tot.loc[a:b], ex.loc[a:b]
    if len(sub_tot) < 12:
        continue
    t_ = perf_table(sub_tot, sub_ex, ["CI net", "CI", "CVOL", "MOM"])
    for s in ["CI net", "CI", "CVOL", "MOM"]:
        crash_rows.append({"Period": t, "Strategy": s, "Cumulative return": t_.loc["Final value of $1", s] - 1,
                            "Worst month": t_.loc["Worst month", s], "Max drawdown": t_.loc["Max drawdown", s],
                            "Sharpe": t_.loc["Sharpe ratio", s]})
T3 = pd.DataFrame(crash_rows).set_index(["Period", "Strategy"]) if crash_rows else pd.DataFrame()
st.markdown("**Table 3 — Crash-period performance (gross)**")
if not T3.empty:
    st.dataframe(T3.style.format({"Cumulative return": "{:.1%}", "Worst month": "{:.1%}",
                                   "Max drawdown": "{:.1%}", "Sharpe": "{:.2f}"}), use_container_width=True)

# ============================================================================
# 9. Figure 3 — exposure & volatility forecast
# ============================================================================
st.subheader("4. Allocation rule — exposure over time")
fig3, axes3 = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
t_axis = W.index.to_timestamp()
on = sig.loc[idx, "crash"].values
for a in axes3:
    a.fill_between(t_axis, 0, 1, where=on, transform=a.get_xaxis_transform(), color=COLORS["CI"], alpha=0.15, lw=0, step="mid")
axes3[0].plot(t_axis, W["CI"], color=COLORS["CI"], lw=1.1, label="CI weight")
axes3[0].axhline(1, color="#666666", lw=0.8, ls="--", label="MOM weight = 1")
axes3[0].axhline(0, color="#191919", lw=0.6)
axes3[0].set_ylabel("Weight on WML")
axes3[0].legend(frameon=False, loc="lower right", fontsize=9)
axes3[0].set_title("Figure 3 – Exposure to momentum (shaded: crash indicator on)", loc="left", fontsize=11)
axes3[1].plot(t_axis, sig.loc[idx, "sigma_hat"], color="#191919", lw=0.9)
axes3[1].set_ylabel("Forecast WML vol (ann.)")
for a in axes3:
    style_axes(a)
st.pyplot(fig3)
plt.close(fig3)

# ============================================================================
# 10. Figure 4 — bar chart of key measures
# ============================================================================
st.subheader("5. Key performance measures")
fig4, axes4 = plt.subplots(1, 4, figsize=(16, 3.6))
for ax, m in zip(axes4, ["Ann. average return", "Ann. volatility", "Sharpe ratio", "Information ratio"]):
    vals = T1.loc[m, STRATS]
    bars = ax.bar(STRATS, vals.fillna(0), color=[COLORS[s] for s in STRATS], width=0.6)
    for bx, v in zip(bars, vals):
        if pd.notna(v):
            ax.annotate(f"{v:.1%}" if m in PCT_ROWS else f"{v:.2f}", (bx.get_x() + bx.get_width() / 2, v),
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=9,
                        xytext=(0, 2 if v >= 0 else -2), textcoords="offset points")
    ax.set_title(m, fontsize=10, loc="left")
    ax.axhline(0, color="#191919", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
fig4.suptitle(f"Figure 4 – Key performance measures (full sample; CI net after {tc_base_bps} bps costs, others gross)",
              x=0.01, ha="left")
st.pyplot(fig4)
plt.close(fig4)

# ============================================================================
# 11. Figure 5 — drawdowns
# ============================================================================
st.subheader("6. Drawdowns")
fig5, ax5 = plt.subplots(figsize=(11, 4))
for s in STRATS:
    w_ = cum(tot[s])
    dd = w_ / w_.cummax() - 1
    ax5.plot(dd.index.to_timestamp(how="end"), dd.values * 100, color=COLORS[s],
              lw=1.2 if s != "Market" else 1.0, ls="-" if s != "Market" else "--",
              label=f"{s} (max {dd.min():.0%})")
ax5.set_title("Figure 5 – Drawdown from previous peak (%)", loc="left", fontsize=11)
ax5.set_ylabel("Drawdown (%)")
ax5.legend(frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.12), fontsize=9)
style_axes(ax5)
st.pyplot(fig5)
plt.close(fig5)

# ============================================================================
# 12. Table 2 — sub-period performance
# ============================================================================
st.subheader("7. Stability over time")
subs = [("Full sample", str(idx[0]), str(idx[-1])), ("1929–1969", str(idx[0]), "1969-12"),
        ("1970–1999", "1970-01", "1999-12"), ("2000–latest", "2000-01", str(idx[-1])),
        ("Last 10 years", str(idx[-1] - 119), str(idx[-1]))]
rows = []
for name, a, b in subs:
    sub = tot.loc[a:b]
    if len(sub) < 12:
        continue
    t_ = perf_table(sub, ex.loc[a:b], STRATS)
    for s in STRATS:
        rows.append({"Period": name, "Strategy": s, "Months": len(sub),
                     "Ann. return": t_.loc["Ann. average return", s], "Volatility": t_.loc["Ann. volatility", s],
                     "Sharpe": t_.loc["Sharpe ratio", s], "Beta": t_.loc["Beta", s]})
T2 = pd.DataFrame(rows).set_index(["Period", "Strategy"])
st.dataframe(T2.style.format({"Ann. return": "{:.2%}", "Volatility": "{:.2%}", "Sharpe": "{:.2f}", "Beta": "{:.2f}"}),
             use_container_width=True)
st.download_button("⬇️ Download Table 2 (CSV)", T2.to_csv().encode(), "table2_subperiods.csv", "text/csv")

# ============================================================================
# 13. Table 4 — ten worst MOM months
# ============================================================================
st.subheader("8. The ten worst plain-momentum months")
worst = tot.loc[idx, "MOM"].nsmallest(10).index
T4 = pd.DataFrame({
    "MOM": tot.loc[worst, "MOM"], "CVOL": tot.loc[worst, "CVOL"], "CI": tot.loc[worst, "CI"],
    "CI net": tot.loc[worst, "CI net"], "Market (t)": mkt_m.loc[worst],
    "CI on": sig.loc[worst, "crash"], "CI weight": W.loc[worst, "CI"],
})
st.dataframe(T4.style.format({c: "{:.1%}" for c in ["MOM", "CVOL", "CI", "CI net", "Market (t)"]} |
                              {"CI weight": "{:.2f}"}), use_container_width=True)

# ============================================================================
# 14. Table 5 — cost sensitivity
# ============================================================================
st.subheader("9. Sensitivity to trading costs")
TC_BPS_GRID = sorted(set([0, 10, 25, 50, tc_base_bps]))
cost_rows = []
for c in TC_BPS_GRID:
    ex_c, tot_c, tr = backtest(W, wml_m, rf_m, c, replacement=REPLACEMENT_RATE)
    t_ = perf_table(pd.concat([tot_c, tot["Market"]], axis=1), pd.concat([ex_c, ex["Market"]], axis=1),
                    ["CI", "CVOL", "MOM"])
    for s in ["CI", "CVOL", "MOM"]:
        cost_rows.append({"Cost (bps, one-way)": c, "Strategy": s,
                           "Avg. monthly turnover (both legs)": tr[s].mean(),
                           "Ann. return": t_.loc["Ann. average return", s], "Sharpe": t_.loc["Sharpe ratio", s],
                           "Final value of $1": t_.loc["Final value of $1", s]})
T5 = pd.DataFrame(cost_rows).set_index(["Cost (bps, one-way)", "Strategy"])

mkt_sr = T1.loc["Sharpe ratio", "Market"]
grid = np.arange(0, 101)
sr_ci = []
for c in grid:
    e_, _, _ = backtest(W, wml_m, rf_m, c, replacement=REPLACEMENT_RATE)
    sr_ci.append(e_["CI"].mean() / e_["CI"].std() * np.sqrt(12))
above = grid[np.array(sr_ci) > mkt_sr]
be = above.max() if len(above) else 0
st.write(f"Market Sharpe ratio (no costs charged): **{mkt_sr:.2f}**. "
         f"Break-even one-way cost for CI vs market Sharpe ratio: about **{be} bps**.")
st.dataframe(T5.style.format({"Avg. monthly turnover (both legs)": "{:.2f}", "Ann. return": "{:.2%}",
                               "Sharpe": "{:.2f}", "Final value of $1": "{:,.0f}"}), use_container_width=True)

# ============================================================================
# 15. Table 6 — leverage cap sensitivity
# ============================================================================
st.subheader("10. Effect of the leverage cap")
rob = {}
for cap in sorted(set([None, 2.0, max_leverage, 1.0, 0.5]), key=lambda x: (x is None, x)):
    Wc = make_weights(sig, idx, SIGMA_TARGET, cap)[["CVOL", "CI"]]
    e_, t_, _ = backtest(Wc, wml_m, rf_m, replacement=REPLACEMENT_RATE)
    e_["Market"], t_["Market"] = ex["Market"], tot["Market"]
    p = perf_table(t_, e_, ["CI", "CVOL"])
    for s in ["CI", "CVOL"]:
        row = p[s][["Ann. average return", "Ann. volatility", "Sharpe ratio", "Beta", "Max drawdown"]].copy()
        row["Max gross exposure"] = 2 * Wc[s].abs().max()
        label = "uncapped" if cap is None else f"|w| ≤ {cap}" + (" (selected)" if cap == max_leverage else "")
        rob[(label, s)] = row
T6 = pd.DataFrame(rob).T
st.dataframe(T6.style.format({"Ann. average return": "{:.2%}", "Ann. volatility": "{:.2%}", "Sharpe ratio": "{:.3f}",
                               "Beta": "{:.2f}", "Max drawdown": "{:.1%}", "Max gross exposure": "{:.0%}"}),
             use_container_width=True)

# ============================================================================
# 16. Table 9 — diversification mixes
# ============================================================================
st.subheader("11. Diversification: CI as a satellite allocation")
div_rows = {}
for label, (a, b) in {"Full sample": (str(idx[0]), str(idx[-1])), "2000–latest": ("2000-01", str(idx[-1]))}.items():
    sub = tot.loc[a:b]
    if len(sub) < 12:
        continue
    tt = pd.DataFrame(index=sub.index)
    for wci in MIX_WEIGHTS:
        name = "100% Market" if wci == 0 else f"{1-wci:.0%} Market / {wci:.0%} CI"
        tt[name] = (1 - wci) * sub["Market"] + wci * sub["CI net"]
    tt["Market"] = sub["Market"]
    ee = tt.sub(rf_m.loc[tt.index], axis=0)
    p = perf_table(tt, ee, [c for c in tt.columns if c != "Market"])
    for c in p.columns:
        div_rows[(label, c)] = p[c][["Ann. average return", "Ann. volatility", "Sharpe ratio", "Beta", "Max drawdown"]]
T9 = pd.DataFrame(div_rows).T
corr = tot[["CI net", "Market"]].corr().iloc[0, 1]
st.write(f"Correlation of monthly CI (net) and market returns: **{corr:.2f}**")
st.dataframe(T9.style.format({"Ann. average return": "{:.2%}", "Ann. volatility": "{:.2%}", "Sharpe ratio": "{:.2f}",
                               "Beta": "{:.2f}", "Max drawdown": "{:.1%}"}), use_container_width=True)

# ============================================================================
# 17. Table 7 — value vs equal weighted robustness (optional, heavier)
# ============================================================================
with st.expander("12. Robustness: value- vs equal-weighted deciles (reloads data, slower)"):
    if st.button("Run value- vs equal-weighted comparison"):
        rob_w = {}
        with st.spinner("Downloading value- and equal-weighted decile data…"):
            for name, b in [("Value-weighted", 0), ("Equal-weighted", 1)]:
                mm, _s1 = _load("mom_m", end_date, b)
                md_, _s2 = _load("mom_d", end_date, b)
                wm = mm[mm.columns[-1]] - mm[mm.columns[0]]
                wd = md_[md_.columns[-1]] - md_[md_.columns[0]]
                sg = build_signals(wd, wm, mkt_m, mkt_ex_d, vol_window, beta_window, bear_months)
                Wb = make_weights(sg, idx, SIGMA_TARGET, max_leverage)
                e_, t_, _ = backtest(Wb, wm, rf_m, replacement=REPLACEMENT_RATE)
                e_["Market"], t_["Market"] = ex["Market"], tot["Market"]
                p = perf_table(t_, e_, ["CI", "CVOL", "MOM"])
                for s in ["CI", "CVOL", "MOM"]:
                    rob_w[(name, s)] = p[s][["Ann. average return", "Ann. volatility", "Sharpe ratio", "Beta",
                                              "Worst month", "Max drawdown"]]
        T7 = pd.DataFrame(rob_w).T
        st.dataframe(T7.style.format({"Ann. average return": "{:.2%}", "Ann. volatility": "{:.2%}",
                                       "Sharpe ratio": "{:.2f}", "Beta": "{:.2f}", "Worst month": "{:.1%}",
                                       "Max drawdown": "{:.1%}"}), use_container_width=True)

# ============================================================================
# 18. Holdings snapshot
# ============================================================================
with st.expander("13. Current holdings snapshot"):
    try:
        n_firms, avg_size = load_holdings(end_date)
        last = n_firms.index[-1]
        H = pd.DataFrame({
            "Firms (latest month)": n_firms.loc[last, [lo, hi]],
            "Avg. firms 2000–latest": n_firms.loc["2000-01":, [lo, hi]].mean(),
            "Avg. market cap, USD bn (latest)": avg_size.loc[last, [lo, hi]] / 1000,
        }, index=[lo, hi]).rename(index={lo: "Short leg (Lo PRIOR)", hi: "Long leg (Hi PRIOR)"})
        st.write(f"Holdings in {last}: {int(n_firms.loc[last].sum()):,} firms across all ten deciles; "
                 f"{int(n_firms.loc[last, [lo, hi]].sum()):,} in the two legs of the strategy")
        st.dataframe(H.round(1), use_container_width=True)
    except Exception as e:
        st.info(f"Holdings data unavailable: {e}")

# ============================================================================
# 19. Full monthly backtest download
# ============================================================================
st.subheader("Download full backtest")
monthly = pd.concat([W.add_prefix("w_"), sig.loc[idx], tot.add_prefix("ret_")], axis=1)
st.download_button("⬇️ Download monthly backtest (CSV)", monthly.to_csv().encode(),
                    "monthly_backtest.csv", "text/csv")

st.caption(
    "All results are hypothetical backtests, not the record of an actual fund. Past performance is not a "
    "reliable indicator of future results. Source: Kenneth R. French Data Library, Tuck School of Business."
)
