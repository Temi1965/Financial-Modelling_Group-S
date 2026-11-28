"""
Crash-Managed US Momentum
=========================
An interactive research terminal for risk-managed equity momentum.

Backtests a dollar-neutral US equity momentum strategy under three
risk-management regimes and reports its performance against the US equity
market, over any sample from 1929 to the present month.

Buying past winners and shorting past losers is one of the most robust return
patterns in equities, and one of the most dangerous: the unmanaged strategy
lost 78% in August 1932 and 95% peak-to-trough. This tool implements the two
best-known remedies and lets you examine, assumption by assumption, how much
of momentum's reward survives them once risk management and trading costs are
accounted for.

Strategies
----------
MOM    Plain momentum. Long the top decile of 12-2 month returns, short the
       bottom decile, at constant unit exposure. The unmanaged baseline.

CVOL   Volatility-targeted momentum. Exposure is set to a target volatility
       divided by a forecast of momentum's own volatility, so portfolio risk
       stays near its target instead of exploding in turbulent markets.

CI     Crash-managed momentum. As CVOL, but the position is reversed — long
       losers, short winners — when a crash state is detected: a market that
       has fallen over two years, has just turned upward, and in which the
       beta of momentum has gone negative. Those are the conditions in which
       beaten-down high-beta losers rebound violently and the short leg does
       the damage.

Each strategy is reported gross, and the crash-managed strategy also net of
trading costs, which for a monthly-rebalanced long/short book are large enough
to decide on their own whether the strategy is viable.

Usage
-----
    streamlit run app.py

Work from the sidebar: every control re-runs the full backtest, and every
figure, table and benchmark comparison updates with it. The controls are
ordered by how much they matter to the result.

    Trading cost        The decisive assumption. Charged on all notional
                        traded in both legs. Watch the break-even figure on
                        the first tab: above that cost, the strategy no longer
                        beats the market on a risk-adjusted basis.
    Replacement rate    How much of each leg the monthly re-sort actually
                        turns over. This cannot be measured from decile
                        return data, so it is an input to be stress-tested
                        rather than a known quantity.
    Target volatility   The risk level the strategy aims at.
    Exposure cap        A hard leverage limit. A cap of 1.5 permits at most
                        300% gross equity exposure at 0% net.
    Estimation windows  Sensitivity of the volatility forecast and the crash
                        signal to the look-back period used.
    Sample and universe Sub-period behaviour, and value- against
                        equal-weighted decile construction.

Five tabs cover performance against the benchmark, the allocation rule and
current positioning, costs and implementation, risks and robustness, and the
underlying data and method.

Data
----
Kenneth R. French Data Library (Tuck School of Business, Dartmouth College),
retrieved live through the pandas-datareader API with a direct HTTP download as
fallback: the ten portfolios formed on prior (12-2) return, monthly and daily,
plus the Fama-French three factors, monthly and daily, for the market return
and the one-month Treasury-bill rate. The decile portfolios are built from
CRSP, which retains delisted firms and their delisting returns. No data is
bundled with the application; the first run downloads it and caches it for
24 hours.

Method
------
Every allocation decision for month t uses only data observed up to the last
trading day of month t-1. The point-in-time table on the allocation tab makes
that lag explicit, month by month. Returns are monthly and include dividends.
Means are annualised by 12 and standard deviations by the square root of 12.
The Sharpe ratio uses returns in excess of the one-month bill. Alpha and beta
come from a CAPM regression of monthly excess returns on the market excess
return, with alpha annualised and beta reported as estimated.

Limitations
-----------
Results are hypothetical backtests, not the record of a traded fund. Modelled
costs cover commission and spread on traded notional only: management fees,
stock-borrowing costs on the short leg, market impact and short recalls are not
included and would each reduce returns further. The deciles are paper
portfolios of roughly 1,150 stocks, and the crash rule was formulated with
knowledge of the historical crashes it detects, so its backtested performance
should not be read as out-of-sample evidence. Nothing here is investment
advice.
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
# 0. Reference configuration — the strategy's documented baseline
# ============================================================================
NB = dict(
    START_DATE="1929-02-01",
    END_DATE="2026-09-30",
    SIGMA_TARGET=0.12,
    VOL_WINDOW=126,
    BETA_WINDOW=126,
    BEAR_MONTHS=24,
    MAX_LEVERAGE=1.5,
    WEIGHTING="value",
    TC_BASE_BPS=25,
    REPLACEMENT_RATE=0.70,
)
TC_BPS_GRID = [0, 10, 25, 50]
REPLACEMENT_GRID = [0.5, 0.7, 0.9]

# Published baseline results, used only by the validation check on the last tab.
BASELINE = {
    ("Ann. average return", "CI net"): 0.1259, ("Ann. volatility", "CI net"): 0.1587,
    ("Sharpe ratio", "CI net"): 0.59, ("Beta", "CI net"): -0.02, ("Max drawdown", "CI net"): -0.348,
    ("Ann. average return", "CI"): 0.1974, ("Ann. volatility", "CI"): 0.1604,
    ("Sharpe ratio", "CI"): 1.04, ("Beta", "CI"): -0.03, ("Max drawdown", "CI"): -0.304,
    ("Ann. average return", "CVOL"): 0.1774, ("Ann. volatility", "CVOL"): 0.1621,
    ("Sharpe ratio", "CVOL"): 0.90, ("Beta", "CVOL"): -0.17, ("Max drawdown", "CVOL"): -0.436,
    ("Ann. average return", "MOM"): 0.1647, ("Ann. volatility", "MOM"): 0.2786,
    ("Sharpe ratio", "MOM"): 0.48, ("Beta", "MOM"): -0.55, ("Max drawdown", "MOM"): -0.955,
    ("Ann. average return", "Market"): 0.1108, ("Ann. volatility", "Market"): 0.1843,
    ("Sharpe ratio", "Market"): 0.42, ("Beta", "Market"): 1.00, ("Max drawdown", "Market"): -0.837,
}
THESIS = {"Sharpe ratio": [0.46, 0.90, 1.06], "Skewness": [-2.21, -0.29, 1.02],
          "Excess kurtosis": [16.05, 1.99, 6.56]}

COLORS = {"CI net": "#1F3864", "CI": "#257de0", "CVOL": "#f47230",
          "MOM": "#00b894", "Market": "#666666", "T-bills": "#b0b0b0"}
STRATS = ["CI net", "CI", "CVOL", "MOM", "Market"]

BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {"mom_m": "10_Portfolios_Prior_12_2_CSV.zip",
         "mom_d": "10_Portfolios_Prior_12_2_Daily_CSV.zip",
         "ff_m": "F-F_Research_Data_Factors_CSV.zip",
         "ff_d": "F-F_Research_Data_Factors_daily_CSV.zip"}
PDR_NAMES = {"mom_m": "10_Portfolios_Prior_12_2", "mom_d": "10_Portfolios_Prior_12_2_Daily",
             "ff_m": "F-F_Research_Data_Factors", "ff_d": "F-F_Research_Data_Factors_daily"}

PCT_ROWS = ["Ann. average return", "CAGR", "Ann. volatility", "Alpha (ann.)",
            "Worst month", "Best month", "Max drawdown"]

# ============================================================================
# 1. Data access — pandas-datareader API first, direct HTTP download as fallback
# ============================================================================
def fetch_french(fname, block=0, pct=True):
    """Download a French-library zip and return one data block as a DataFrame (decimals)."""
    last_err = None
    content = None
    for _ in range(3):
        try:
            r = requests.get(BASE_URL + fname, timeout=90,
                             headers={"User-Agent": "Mozilla/5.0 (compatible; academic research)"})
            r.raise_for_status()
            content = r.content
            break
        except Exception as e:
            last_err = e
    if content is None:
        raise RuntimeError(f"Could not download {fname}: {last_err}")

    with zipfile.ZipFile(io.BytesIO(content)) as z:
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


@st.cache_data(show_spinner=False, persist="disk", ttl=60 * 60 * 24)
def load_all_data(end_date, weighting):
    blk = 0 if weighting == "value" else 1
    sources = {}
    mom_m, sources["10 portfolios formed on prior (12-2) return, monthly"] = _load("mom_m", end_date, blk)
    mom_d, sources["10 portfolios formed on prior (12-2) return, daily"] = _load("mom_d", end_date, blk)
    ff_m, sources["Fama-French 3 factors, monthly"] = _load("ff_m", end_date, 0)
    ff_d, sources["Fama-French 3 factors, daily"] = _load("ff_d", end_date, 0)
    return mom_m, mom_d, ff_m, ff_d, sources


@st.cache_data(show_spinner=False, persist="disk", ttl=60 * 60 * 24)
def load_holdings(end_date):
    end = pd.Period(end_date, "M")
    return (fetch_french(FILES["mom_m"], 2, pct=False).loc[:end],
            fetch_french(FILES["mom_m"], 3, pct=False).loc[:end])


# ============================================================================
# 2. Strategy construction: signals, exposure, turnover, returns
# ============================================================================
def build_signals(wml_d, wml_m, mkt_m, mkt_ex_d, vol_window, beta_window, bear_months):
    """All signals for month t, computed from data up to the end of month t-1."""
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
    sig = pd.DataFrame({   # shift(1): the value known at the end of t-1 is used for month t
        "sigma_hat": sigma_ann.shift(1), "beta_mom": beta_mom.shift(1), "mkt_2y": mkt_2y.shift(1),
        "bear": bear.shift(1), "rebound": rebound.shift(1), "crash": crash.shift(1),
    }).reindex(wml_m.index)
    sig[["bear", "rebound", "crash"]] = sig[["bear", "rebound", "crash"]].astype("boolean").fillna(False).astype(bool)
    return sig


def make_weights(sig, idx, sigma_target, cap):
    scale = sigma_target / sig.loc[idx, "sigma_hat"]
    if cap is not None:
        scale = scale.clip(upper=cap)
    return pd.DataFrame({"MOM": 1.0, "CVOL": scale,
                         "CI": np.where(sig.loc[idx, "crash"], -scale, scale)}, index=idx)


def turnover(w, replacement):
    """Notional traded per month per unit of capital, counting BOTH legs."""
    prev = w.shift(1).fillna(0.0)
    same_side = np.sign(w) == np.sign(prev)
    kept = pd.Series(np.where(same_side, np.minimum(w.abs(), prev.abs()), 0.0), index=w.index)
    one_leg = w.abs() + prev.abs() - 2 * kept * (1 - replacement)
    return 2 * one_leg


def backtest(W, wml_series, rf_m, tc_bps=0.0, replacement=NB["REPLACEMENT_RATE"]):
    wml = wml_series.loc[W.index]
    gross = W.mul(wml, axis=0)
    traded = W.apply(lambda w: turnover(w, replacement))
    ex = gross - traded * tc_bps / 1e4
    total = ex.add(rf_m.loc[W.index], axis=0)
    return ex, total, traded


def cum(r):
    """Cumulative wealth of $1, with the series starting at exactly 1.00."""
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
    mkt_ex, mkt_tot = ex["Market"], tot["Market"]
    for s in cols:
        r, e = tot[s].dropna(), ex[s].dropna()
        a, b, ta, res = capm(e, mkt_ex.loc[e.index])
        wealth = (1 + r).cumprod()
        d = r - mkt_tot.loc[r.index]
        rows[s] = {
            "Ann. average return": r.mean() * 12,
            "CAGR": wealth.iloc[-1] ** (12 / len(r)) - 1,
            "Ann. volatility": r.std() * np.sqrt(12),
            "Sharpe ratio": e.mean() / e.std() * np.sqrt(12),
            "Alpha (ann.)": a * 12 if s != "Market" else 0.0,
            "t(alpha)": ta if s != "Market" else np.nan,
            "Beta": b,
            "Information ratio": (a * 12) / (res.std(ddof=1) * np.sqrt(12)) if s != "Market" else np.nan,
            "Information ratio vs market": (d.mean() * 12 / (d.std() * np.sqrt(12))) if s != "Market" else np.nan,
            "Skewness": r.skew(),
            "Excess kurtosis": r.kurt(),
            "Worst month": r.min(),
            "Best month": r.max(),
            "Max drawdown": (wealth / wealth.cummax() - 1).min(),
            "Final value of $1": wealth.iloc[-1],
        }
    return pd.DataFrame(rows)


# ============================================================================
# 3. One cached pipeline: data -> signals -> weights -> returns -> tables
# ============================================================================
@st.cache_data(show_spinner="Running backtest…")
def run_pipeline(start_date, end_date, weighting, sigma_target, vol_window,
                 beta_window, bear_months, cap, tc_bps, replacement):
    mom_m, mom_d, ff_m, ff_d, sources = load_all_data(end_date, weighting)

    lo, hi = mom_m.columns[0], mom_m.columns[-1]
    wml_m = (mom_m[hi] - mom_m[lo]).rename("WML")
    wml_d = (mom_d[mom_d.columns[-1]] - mom_d[mom_d.columns[0]]).rename("WML")
    rf_m = ff_m["RF"]
    mkt_m = (ff_m["Mkt-RF"] + ff_m["RF"]).rename("Market")
    mkt_ex_m = ff_m["Mkt-RF"]
    mkt_ex_d = ff_d["Mkt-RF"].reindex(wml_d.index)

    sig = build_signals(wml_d, wml_m, mkt_m, mkt_ex_d, vol_window, beta_window, bear_months)

    start = pd.Period(start_date, "M")
    end = min(pd.Period(end_date, "M"), wml_m.index[-1], mkt_m.index[-1])
    idx = wml_m.loc[start:end].index
    W = make_weights(sig, idx, sigma_target, cap)
    if W.isna().any().any():
        W = W.dropna()
        idx = W.index

    ex, tot, traded = backtest(W, wml_m, rf_m, 0.0, replacement)
    ex_net, tot_net, _ = backtest(W, wml_m, rf_m, tc_bps, replacement)
    ex["CI net"], tot["CI net"] = ex_net["CI"], tot_net["CI"]
    tot["Market"], ex["Market"] = mkt_m.loc[idx], mkt_ex_m.loc[idx]
    tot["T-bills"] = rf_m.loc[idx]

    W_unc = make_weights(sig, idx, sigma_target, None)
    T1 = perf_table(tot, ex, STRATS)

    # --- break-even one-way cost (costs enter linearly, so `traded` is reused) --
    gross_ci = W["CI"] * wml_m.loc[idx]
    mkt_sr = T1.loc["Sharpe ratio", "Market"]
    grid = np.arange(0, 201)
    sr = []
    for c in grid:
        e_ = gross_ci - traded["CI"] * c / 1e4
        sr.append(e_.mean() / e_.std() * np.sqrt(12))
    above = grid[np.array(sr) > mkt_sr]
    breakeven = int(above.max()) if len(above) else 0

    # --- Table 2: sub-periods ------------------------------------------------
    subs = [("Full sample", str(idx[0]), str(idx[-1])), ("1929–1969", str(idx[0]), "1969-12"),
            ("1970–1999", "1970-01", "1999-12"), ("2000–latest", "2000-01", str(idx[-1])),
            ("Last 10 years", str(idx[-1] - 119), str(idx[-1])),
            ("Since thesis (2025-07+)", "2025-07", str(idx[-1]))]
    rows = []
    for name, a, b in subs:
        sub = tot.loc[a:b]
        if len(sub) < 12:
            continue
        t_ = perf_table(sub, ex.loc[a:b], STRATS)
        for s in STRATS:
            rows.append({"Period": name, "Strategy": s, "Months": len(sub),
                         "Ann. return": t_.loc["Ann. average return", s],
                         "Volatility": t_.loc["Ann. volatility", s],
                         "Sharpe": t_.loc["Sharpe ratio", s],
                         "Alpha": t_.loc["Alpha (ann.)", s], "Beta": t_.loc["Beta", s]})
    T2 = pd.DataFrame(rows).set_index(["Period", "Strategy"])

    # --- Table 3: crash periods ----------------------------------------------
    periods = [("1930-01", "1939-12", "Panel A: 1930s"), ("2000-01", "2009-12", "Panel B: 2000s"),
               (max("2019-01", str(idx[0])), str(idx[-1]), f"Panel C: 2019–{idx[-1]}")]
    crash_rows = []
    for a, b, t in periods:
        if len(tot.loc[a:b]) < 12:
            continue
        t_ = perf_table(tot.loc[a:b], ex.loc[a:b], ["CI net", "CI", "CVOL", "MOM"])
        for s in ["CI net", "CI", "CVOL", "MOM"]:
            crash_rows.append({"Period": t, "Strategy": s,
                               "Cumulative return": t_.loc["Final value of $1", s] - 1,
                               "Worst month": t_.loc["Worst month", s],
                               "Max drawdown": t_.loc["Max drawdown", s],
                               "Skewness": t_.loc["Skewness", s],
                               "Excess kurtosis": t_.loc["Excess kurtosis", s],
                               "Sharpe": t_.loc["Sharpe ratio", s]})
    T3 = pd.DataFrame(crash_rows).set_index(["Period", "Strategy"]) if crash_rows else pd.DataFrame()

    # --- Table 4: ten worst MOM months ---------------------------------------
    worst = tot.loc[idx, "MOM"].nsmallest(10).index
    T4 = pd.DataFrame({
        "MOM": tot.loc[worst, "MOM"], "CVOL": tot.loc[worst, "CVOL"], "CI": tot.loc[worst, "CI"],
        "CI net": tot.loc[worst, "CI net"], "Market (t)": mkt_m.loc[worst],
        "Market 2Y (t-1)": sig.loc[worst, "mkt_2y"], "beta_MOM (t-1)": sig.loc[worst, "beta_mom"],
        "sigma_hat (t-1)": sig.loc[worst, "sigma_hat"], "CI on": sig.loc[worst, "crash"],
        "CVOL weight": W.loc[worst, "CVOL"], "CI weight": W.loc[worst, "CI"]})

    # --- Table 5 / 5b: cost and replacement sensitivity ----------------------
    cost_grid = sorted(set(TC_BPS_GRID + [tc_bps]))
    cost_rows = []
    for c in cost_grid:
        ex_c, tot_c, tr = backtest(W, wml_m, rf_m, c, replacement)
        tot_c["Market"], ex_c["Market"] = tot["Market"], ex["Market"]
        t_ = perf_table(tot_c, ex_c, ["CI", "CVOL", "MOM"])
        for s in ["CI", "CVOL", "MOM"]:
            cost_rows.append({"Cost (bps, one-way)": c, "Strategy": s,
                              "Avg. monthly turnover (both legs)": tr[s].mean(),
                              "Ann. return": t_.loc["Ann. average return", s],
                              "Sharpe": t_.loc["Sharpe ratio", s],
                              "Alpha": t_.loc["Alpha (ann.)", s],
                              "Final value of $1": t_.loc["Final value of $1", s]})
    T5 = pd.DataFrame(cost_rows).set_index(["Cost (bps, one-way)", "Strategy"])

    rep_rows = {}
    for rr in sorted(set(REPLACEMENT_GRID + [replacement])):
        for c in [x for x in cost_grid if x > 0]:
            e_, t_, tr_ = backtest(W, wml_m, rf_m, c, rr)
            rep_rows[(f"{rr:.0%} replaced", f"{c} bps")] = {
                "CI turnover": tr_["CI"].mean(), "CI ann. return": t_["CI"].mean() * 12,
                "CI Sharpe": e_["CI"].mean() / e_["CI"].std() * np.sqrt(12)}
    T5b = pd.DataFrame(rep_rows).T

    # --- Table 6: leverage cap ------------------------------------------------
    rob = {}
    for cp in sorted(set([None, 2.0, cap, 1.0, 0.5]), key=lambda x: (x is None, x)):
        Wc = make_weights(sig, idx, sigma_target, cp)[["CVOL", "CI"]]
        e_, t_, _ = backtest(Wc, wml_m, rf_m, 0.0, replacement)
        e_["Market"], t_["Market"] = ex["Market"], tot["Market"]
        p = perf_table(t_, e_, ["CI", "CVOL"])
        for s in ["CI", "CVOL"]:
            row = p[s][["Ann. average return", "Ann. volatility", "Sharpe ratio", "Alpha (ann.)",
                        "Beta", "Information ratio", "Max drawdown"]].copy()
            row["Max gross exposure"] = 2 * Wc[s].abs().max()
            label = "uncapped" if cp is None else f"|w| <= {cp}" + (" (selected)" if cp == cap else "")
            rob[(label, s)] = row
    T6 = pd.DataFrame(rob).T

    # --- Table 8: replication check against published research ---------------
    ex_u, tot_u, _ = backtest(W_unc, wml_m, rf_m, 0.0, replacement)
    ex_u["Market"], tot_u["Market"] = ex["Market"], tot["Market"]
    th = slice("1929-02", "2025-06")
    T8 = pd.DataFrame()
    if len(tot_u.loc[th]) >= 24:
        T8 = perf_table(tot_u.loc[th], ex_u.loc[th], ["MOM", "CVOL", "CI"]).loc[
            ["Sharpe ratio", "Skewness", "Excess kurtosis"]]
        for key, vals in THESIS.items():
            T8.loc[f"{key} (thesis)"] = vals

    return dict(idx=idx, sig=sig, W=W, W_unc=W_unc, ex=ex, tot=tot, traded=traded,
                T1=T1, T2=T2, T3=T3, T4=T4, T5=T5, T5b=T5b, T6=T6, T8=T8,
                breakeven=breakeven, mkt_sr=mkt_sr, sources=sources, periods=periods,
                lo=lo, hi=hi, rf_m=rf_m, wml_m=wml_m)


# ============================================================================
# 4. Formatting helpers
# ============================================================================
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


# ============================================================================
# 5. Sidebar — the assumptions the user can change
# ============================================================================
if "reset" not in st.session_state:
    st.session_state.reset = 0

st.sidebar.title("Assumptions")
st.sidebar.caption("Every control re-runs the full backtest. The defaults are the documented baseline.")

if st.sidebar.button("Reset to baseline", use_container_width=True):
    st.session_state.reset += 1
    st.rerun()

k = st.session_state.reset   # widget-key suffix: bumping it restores the defaults below

st.sidebar.markdown("##### Trading costs — the headline assumption")
tc_bps = st.sidebar.slider("One-way trading cost (bps, both legs)", 0, 100,
                           NB["TC_BASE_BPS"], 1, key=f"tc{k}",
                           help="Charged on all notional traded in both legs. Baseline: 25 bps.")
replacement = st.sidebar.slider("Share of each leg replaced at the monthly re-sort", 0.10, 1.00,
                                NB["REPLACEMENT_RATE"], 0.05, key=f"rep{k}",
                                help="Cannot be measured from decile return data; baseline assumes 70%.")

st.sidebar.markdown("##### Risk management")
sigma_target = st.sidebar.slider("Target volatility (annualised)", 0.04, 0.24,
                                 NB["SIGMA_TARGET"], 0.01, key=f"sig{k}", format="%.2f")
cap = st.sidebar.slider("Cap on momentum exposure |w|", 0.5, 3.0,
                        NB["MAX_LEVERAGE"], 0.1, key=f"cap{k}",
                        help="|w| <= 1.5 means gross equity exposure of at most 300%.")

st.sidebar.markdown("##### Signal estimation")
WINDOWS = [42, 63, 84, 105, 126, 168, 210, 252]
vol_window = st.sidebar.select_slider("Volatility-forecast window (trading days)", WINDOWS,
                                      NB["VOL_WINDOW"], key=f"vw{k}")
beta_window = st.sidebar.select_slider("Momentum-beta window (trading days)", WINDOWS,
                                       NB["BETA_WINDOW"], key=f"bw{k}")
bear_months = st.sidebar.select_slider("Bear-market look-back (months)", [6, 12, 18, 24, 30, 36],
                                       NB["BEAR_MONTHS"], key=f"bm{k}")

st.sidebar.markdown("##### Sample and universe")
start_date = st.sidebar.text_input("Start date", NB["START_DATE"], key=f"sd{k}")
end_date = st.sidebar.text_input("End date", NB["END_DATE"], key=f"ed{k}")
weighting = st.sidebar.radio("Decile weighting", ["value", "equal"], 0, key=f"wt{k}",
                             format_func=lambda x: "Value-weighted (baseline)" if x == "value"
                             else "Equal-weighted (robustness)")
mix_txt = st.sidebar.text_input("CI weights for the portfolio-mix table (%)", "0, 20, 30", key=f"mx{k}")

st.sidebar.markdown("---")
if st.sidebar.button("Re-download data from source", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

try:
    MIX = sorted(set([0.0] + [float(x) / 100 for x in mix_txt.split(",") if x.strip()]))
except Exception:
    MIX = [0.0, 0.2, 0.3]

at_defaults = (
    start_date.strip() == NB["START_DATE"] and end_date.strip() == NB["END_DATE"]
    and weighting == NB["WEIGHTING"] and vol_window == NB["VOL_WINDOW"]
    and beta_window == NB["BETA_WINDOW"] and bear_months == NB["BEAR_MONTHS"]
    and tc_bps == NB["TC_BASE_BPS"]
    and abs(sigma_target - NB["SIGMA_TARGET"]) < 1e-6
    and abs(cap - NB["MAX_LEVERAGE"]) < 1e-6
    and abs(replacement - NB["REPLACEMENT_RATE"]) < 1e-6
)

# ============================================================================
# 6. Header and pipeline run
# ============================================================================
st.title("Crash-Managed US Momentum")
st.markdown(
    "**A dollar-neutral, low-beta US equity momentum strategy with volatility targeting and a crash "
    "overlay.** Long past winners, short past losers, sized by forecast risk and reversed in crash "
    "conditions. Change any assumption in the sidebar — trading costs first, they decide the "
    "result — and every figure, table and benchmark comparison is recomputed on the full sample."
)

try:
    R = run_pipeline(start_date, end_date, weighting, sigma_target, vol_window,
                     beta_window, bear_months, cap, tc_bps, replacement)
except Exception as e:
    st.error(
        "**Could not build the backtest.** Most often this means the Kenneth R. French Data Library "
        f"could not be reached from this machine.\n\n`{type(e).__name__}: {e}`\n\n"
        "Try the *Re-download data from source* button, and check that the dates are in YYYY-MM-DD form."
    )
    st.stop()

idx, sig, W, tot, ex = R["idx"], R["sig"], R["W"], R["tot"], R["ex"]
T1 = R["T1"]

if at_defaults:
    st.success("Running at the documented baseline — these are the strategy's published figures.")
else:
    st.warning("Settings differ from the baseline, so these figures are a scenario of your own rather "
               "than the published result. *Reset to baseline* in the sidebar restores it.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["1 · Performance vs benchmark", "2 · Allocation rule", "3 · Costs & implementation",
     "4 · Risks & robustness", "5 · Data & method"])

# ============================================================================
# TAB 1 — performance against the benchmark
# ============================================================================
with tab1:
    c = st.columns(6)
    c[0].metric("Ann. return", f"{T1.loc['Ann. average return', 'CI net']:.2%}",
                f"{T1.loc['Ann. average return', 'CI net'] - T1.loc['Ann. average return', 'Market']:+.2%} vs market")
    c[1].metric("Volatility", f"{T1.loc['Ann. volatility', 'CI net']:.2%}",
                f"{T1.loc['Ann. volatility', 'CI net'] - T1.loc['Ann. volatility', 'Market']:+.2%} vs market",
                delta_color="inverse")
    c[2].metric("Sharpe ratio", f"{T1.loc['Sharpe ratio', 'CI net']:.2f}",
                f"{T1.loc['Sharpe ratio', 'CI net'] - T1.loc['Sharpe ratio', 'Market']:+.2f} vs market")
    c[3].metric("Beta", f"{T1.loc['Beta', 'CI net']:.2f}")
    c[4].metric("Max drawdown", f"{T1.loc['Max drawdown', 'CI net']:.1%}",
                f"{T1.loc['Max drawdown', 'CI net'] - T1.loc['Max drawdown', 'Market']:+.1%} vs market")
    c[5].metric("Break-even cost", f"{R['breakeven']} bps",
                help="Highest one-way cost at which CI still beats the market's Sharpe ratio.")
    st.caption(f"Offered product = **CI net**, after {tc_bps} bps per trade. "
               f"Sample {idx[0]} to {idx[-1]} ({len(idx)} months, {len(idx)/12:.1f} years). "
               "Benchmarks: US value-weighted equity market (primary) and one-month T-bills (cash hurdle).")

    fig, ax = plt.subplots(figsize=(11, 5.2))
    plot_cum(ax, tot.loc[idx],
             f"Cumulative total return, {idx[0]} to {idx[-1]} (log scale; all series start at 1)",
             log=True, series=STRATS + ["T-bills"])
    ax.legend(frameon=False, ncol=6, loc="upper left", fontsize=9)
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Terminal value of $1 — " +
               " · ".join(f"**{s}**: ${float(cum(tot[s]).iloc[-1]):,.2f}" for s in STRATS + ["T-bills"]))

    st.markdown("#### Performance measures")
    st.caption(f"CI net after {tc_bps} bps one-way costs on both legs; CI, CVOL and MOM gross of costs. "
               "Alpha and beta from a CAPM regression of monthly excess returns on the market excess "
               "return; alpha annualised, beta not annualised. Sharpe uses returns in excess of T-bills.")
    st.dataframe(fmt_table(T1), use_container_width=True)
    st.download_button("Download performance table (CSV)", T1.to_csv().encode(),
                       "table1_performance.csv", "text/csv")

    with st.expander("What each measure means for the target client"):
        st.markdown(f"""
- **Return** — after costs CI earned {T1.loc['Ann. average return','CI net']:.1%} a year against
  {T1.loc['Ann. average return','Market']:.1%} for the market. The gap between the average return and the
  CAGR ({T1.loc['CAGR','CI net']:.1%}) is compounding: for plain momentum the gap is wide
  ({T1.loc['Ann. average return','MOM']:.1%} against {T1.loc['CAGR','MOM']:.1%}) because crashes
  destroyed capital.
- **Volatility** — {T1.loc['Ann. volatility','CI net']:.1%} a year, against
  {T1.loc['Ann. volatility','Market']:.1%} for the market and {T1.loc['Ann. volatility','MOM']:.1%} for
  plain momentum. It sits above the {sigma_target:.0%} target because the risk forecast reacts with a
  delay to sudden jumps and because of the exposure cap.
- **Sharpe ratio** — {T1.loc['Sharpe ratio','CI net']:.2f} after costs against
  {T1.loc['Sharpe ratio','Market']:.2f} for the market. Gross, the steps of the rule build on each other:
  {T1.loc['Sharpe ratio','MOM']:.2f} (MOM) → {T1.loc['Sharpe ratio','CVOL']:.2f} (CVOL) →
  {T1.loc['Sharpe ratio','CI']:.2f} (CI).
- **Beta** — {T1.loc['Beta','CI net']:.2f}: almost no linear relation to the market. This is *not*
  independence from markets; factor, liquidity and short-squeeze risks remain, and market sensitivity
  varies over time, as the crash indicator itself relies on.
- **Alpha** — {T1.loc['Alpha (ann.)','CI net']:.1%} a year, t = {T1.loc['t(alpha)','CI net']:.1f}. This
  largely reflects the momentum premium, which a single-factor CAPM cannot separate out.
- **Information ratio** — {T1.loc['Information ratio','CI net']:.2f} per unit of non-market risk, but only
  {T1.loc['Information ratio vs market','CI net']:.2f} measured directly against the market: CI deviates
  strongly from the index in both directions, so it is not a substitute for equity exposure.
- **Tail risk** — skewness {T1.loc['Skewness','CI net']:.2f} and excess kurtosis
  {T1.loc['Excess kurtosis','CI net']:.2f}, against {T1.loc['Skewness','MOM']:.2f} and
  {T1.loc['Excess kurtosis','MOM']:.2f} for plain momentum. The worst month was
  {T1.loc['Worst month','CI net']:.1%} instead of {T1.loc['Worst month','MOM']:.1%}.
""")

    st.markdown("#### Stability over time")
    st.dataframe(R["T2"].style.format({"Ann. return": "{:.2%}", "Volatility": "{:.2%}",
                                       "Sharpe": "{:.2f}", "Alpha": "{:.2%}", "Beta": "{:.2f}"}),
                 use_container_width=True)

    st.markdown("#### Value inside an equity portfolio")
    div_rows = {}
    for label, (a, b) in {"Full sample": (str(idx[0]), str(idx[-1])),
                          "2000–latest": ("2000-01", str(idx[-1]))}.items():
        sub = tot.loc[a:b]
        if len(sub) < 12:
            continue
        tt = pd.DataFrame(index=sub.index)
        for wci in MIX:
            nm = "100% Market" if wci == 0 else f"{1-wci:.0%} Market / {wci:.0%} CI"
            tt[nm] = (1 - wci) * sub["Market"] + wci * sub["CI net"]
        tt["Market"] = sub["Market"]
        ee = tt.sub(R["rf_m"].loc[tt.index], axis=0)
        p = perf_table(tt, ee, [c_ for c_ in tt.columns if c_ != "Market"])
        for c_ in p.columns:
            div_rows[(label, c_)] = p[c_][["Ann. average return", "Ann. volatility", "Sharpe ratio",
                                           "Beta", "Max drawdown"]]
    T9 = pd.DataFrame(div_rows).T
    st.caption("Monthly rebalanced mixes of the market and CI net. Correlation of monthly CI net and "
               f"market returns: **{tot[['CI net', 'Market']].corr().iloc[0, 1]:.2f}**. "
               "These are illustrative test allocations, not recommended weights.")
    st.dataframe(T9.style.format({"Ann. average return": "{:.2%}", "Ann. volatility": "{:.2%}",
                                  "Sharpe ratio": "{:.2f}", "Beta": "{:.2f}", "Max drawdown": "{:.1%}"}),
                 use_container_width=True)

# ============================================================================
# TAB 2 — the allocation rule
# ============================================================================
with tab2:
    st.markdown(f"""
At the start of every month *t* the strategy sets its exposure **w** to the winners-minus-losers return
(WML) using only data up to the last trading day of month *t−1*:

1. **Forecast risk** — estimate the volatility of WML from its last {vol_window} daily returns.
2. **Scale and cap** — set w = {sigma_target:.0%} ÷ forecast volatility, capped at {cap:.1f}.
   This step on its own is the constant-volatility strategy **CVOL**.
3. **Reverse in crash states** — if the market fell over the past {bear_months} months, rose last month,
   and the momentum beta is negative, the position is reversed (w = −{sigma_target:.0%} ÷ σ̂).
   This is the crash-indicator strategy **CI**, the offered product.

The investor's monthly return is the T-bill rate **plus** w × WML, minus trading costs.
""")
    m = st.columns(5)
    m[0].metric("Crash indicator on", f"{int(sig.loc[idx, 'crash'].sum())} months",
                f"{sig.loc[idx, 'crash'].mean():.1%} of sample")
    m[1].metric("Average |w|", f"{W['CI'].abs().mean():.2f}")
    m[2].metric("Months at the cap", f"{int((W['CI'].abs() >= cap - 1e-9).sum())}")
    m[3].metric("Avg. gross exposure", f"{2*W['CI'].abs().mean():.0%}")
    m[4].metric("Max gross exposure", f"{2*W['CI'].abs().max():.0%}",
                f"uncapped would be {2*R['W_unc']['CI'].abs().max():.0%}")

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    t_axis = W.index.to_timestamp()
    on = sig.loc[idx, "crash"].values
    for a in axes:
        a.fill_between(t_axis, 0, 1, where=on, transform=a.get_xaxis_transform(),
                       color=COLORS["CI"], alpha=0.15, lw=0, step="mid")
    axes[0].plot(t_axis, W["CI"], color=COLORS["CI"], lw=1.1,
                 label="CI weight (= CVOL weight, sign reversed while the crash indicator is on)")
    axes[0].axhline(1, color="#666666", lw=0.8, ls="--", label="MOM weight = 1")
    axes[0].axhline(0, color="#191919", lw=0.6)
    axes[0].set_ylabel("Weight on WML")
    axes[0].legend(frameon=False, loc="lower right", fontsize=9)
    axes[0].set_title("Exposure to momentum (shaded: crash indicator on)", loc="left", fontsize=11)
    axes[1].plot(t_axis, sig.loc[idx, "sigma_hat"], color="#191919", lw=0.9)
    axes[1].set_ylabel("Forecast WML vol (ann.)")
    for a in axes:
        style_axes(a)
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### Point-in-time check: the last eight decisions")
    st.caption("Each row shows the month being traded next to the month the information came from. "
               "The one-month gap is what rules out look-ahead bias.")
    tail = idx[-8:]
    recent = pd.DataFrame({
        "Signals observed at end of": [str(p - 1) for p in tail],
        "sigma_hat (ann.)": sig.loc[tail, "sigma_hat"].values,
        "beta_MOM": sig.loc[tail, "beta_mom"].values,
        "Market return, prior 2Y": sig.loc[tail, "mkt_2y"].values,
        "Crash indicator": np.where(sig.loc[tail, "crash"].values, "ON", "off"),
        "Weight applied in": [str(p) for p in tail],
        "w (CI)": W.loc[tail, "CI"].values,
        "Realised WML that month": R["wml_m"].loc[tail].values,
    }, index=[str(p) for p in tail])
    st.dataframe(recent.style.format({"sigma_hat (ann.)": "{:.1%}", "beta_MOM": "{:.2f}",
                                      "Market return, prior 2Y": "{:.1%}", "w (CI)": "{:.2f}",
                                      "Realised WML that month": "{:.2%}"}), use_container_width=True)

    st.markdown("#### What the portfolio holds")
    try:
        n_firms, avg_size = load_holdings(end_date)
        last = n_firms.index[-1]
        lo_, hi_ = R["lo"], R["hi"]
        H = pd.DataFrame({
            "Firms (latest month)": n_firms.loc[last, [hi_, lo_]],
            "Avg. firms 2000–latest": n_firms.loc["2000-01":, [hi_, lo_]].mean(),
            "Avg. market cap, USD bn": avg_size.loc[last, [hi_, lo_]] / 1000,
        }, index=[hi_, lo_]).rename(index={hi_: "Long: past winners (top decile)",
                                           lo_: "Short: past losers (bottom decile)"})
        st.caption(f"Holdings in {last}: {int(n_firms.loc[last].sum()):,} firms across all ten deciles, "
                   f"{int(n_firms.loc[last, [lo_, hi_]].sum()):,} of them in the two legs of the strategy.")
        st.dataframe(H.round(1), use_container_width=True)
    except Exception as err:
        st.info(f"Holdings data unavailable: {err}")

# ============================================================================
# TAB 3 — costs and implementation
# ============================================================================
with tab3:
    st.markdown(f"""
Trading costs decide whether the strategy is worthwhile, which is why they are the headline control.
Costs are charged on all notional traded in both legs, assuming **{replacement:.0%}** of each leg is
sold and replaced at the monthly re-sort. Management fees, stock-borrowing fees and market impact are
**not** modelled and would lower returns further.
""")
    c = st.columns(4)
    c[0].metric("CI monthly turnover", f"{R['traded']['CI'].mean():.2f}x",
                help="Notional traded per unit of capital, counting both legs.")
    c[1].metric("MOM monthly turnover", f"{R['traded']['MOM'].mean():.2f}x")
    c[2].metric("Cost drag at this setting",
                f"{T1.loc['Ann. average return', 'CI'] - T1.loc['Ann. average return', 'CI net']:.2%} p.a.")
    c[3].metric("Break-even one-way cost", f"{R['breakeven']} bps",
                help=f"Above this, CI's Sharpe ratio falls below the market's ({R['mkt_sr']:.2f}).")

    st.markdown("#### Sensitivity to the trading-cost assumption")
    st.dataframe(R["T5"].style.format({"Avg. monthly turnover (both legs)": "{:.2f}",
                                       "Ann. return": "{:.2%}", "Sharpe": "{:.2f}",
                                       "Alpha": "{:.2%}", "Final value of $1": "{:,.0f}"}),
                 use_container_width=True)
    st.caption(f"The market is not charged costs (Sharpe ratio {R['mkt_sr']:.2f}).")

    st.markdown("#### Sensitivity to the replacement assumption")
    st.caption("The replacement rate cannot be measured from the French data, so it is tested rather "
               "than estimated.")
    st.dataframe(R["T5b"].style.format({"CI turnover": "{:.2f}", "CI ann. return": "{:.2%}",
                                        "CI Sharpe": "{:.2f}"}), use_container_width=True)

    st.markdown("#### Effect of the leverage cap")
    st.dataframe(R["T6"].style.format({"Ann. average return": "{:.2%}", "Ann. volatility": "{:.2%}",
                                       "Sharpe ratio": "{:.3f}", "Alpha (ann.)": "{:.2%}",
                                       "Beta": "{:.2f}", "Information ratio": "{:.2f}",
                                       "Max drawdown": "{:.1%}", "Max gross exposure": "{:.0%}"}),
                 use_container_width=True)
    st.caption("Gross of costs. The cap is a product rule: it limits gross exposure at almost no cost "
               "in gross Sharpe ratio.")

# ============================================================================
# TAB 4 — risks and robustness
# ============================================================================
with tab4:
    st.markdown("#### Drawdowns")
    fig, ax = plt.subplots(figsize=(11, 4))
    for s in STRATS:
        w_ = cum(tot[s])
        dd = w_ / w_.cummax() - 1
        ax.plot(dd.index.to_timestamp(how="end"), dd.values * 100, color=COLORS[s],
                lw=1.2 if s != "Market" else 1.0, ls="-" if s != "Market" else "--",
                label=f"{s} (max {dd.min():.0%})")
    ax.set_title("Drawdown from previous peak (%)", loc="left", fontsize=11)
    ax.set_ylabel("Drawdown (%)")
    ax.legend(frameon=False, ncol=5, loc="upper left", bbox_to_anchor=(0, -0.12), fontsize=9)
    style_axes(ax)
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### Behaviour in the main momentum-crash periods")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for a, (p0, p1, t) in zip(axes, R["periods"]):
        sub = tot.loc[p0:p1]
        if len(sub) >= 2:
            plot_cum(a, sub, t)
        else:
            a.set_title(t, fontsize=11, loc="left")
            a.text(0.5, 0.5, "No data in range", ha="center", va="center", transform=a.transAxes)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Each panel starts at 1", x=0.01, ha="left")
    st.pyplot(fig)
    plt.close(fig)

    if not R["T3"].empty:
        st.dataframe(R["T3"].style.format({"Cumulative return": "{:.1%}", "Worst month": "{:.1%}",
                                           "Max drawdown": "{:.1%}", "Skewness": "{:.2f}",
                                           "Excess kurtosis": "{:.2f}", "Sharpe": "{:.2f}"}),
                     use_container_width=True)

    st.markdown("#### The ten worst months of plain momentum")
    st.caption("What the rule did in each month: volatility scaling cuts the exposure, and the "
               "indicator reverses it when all three conditions hold.")
    st.dataframe(R["T4"].style.format(
        {c_: "{:.1%}" for c_ in ["MOM", "CVOL", "CI", "CI net", "Market (t)", "Market 2Y (t-1)"]} |
        {"beta_MOM (t-1)": "{:.2f}", "sigma_hat (t-1)": "{:.2f}",
         "CVOL weight": "{:.2f}", "CI weight": "{:.2f}"}), use_container_width=True)

    st.markdown("#### Main risks and limitations")
    st.markdown(f"""
- **Decay of the premium.** The main risk: since 2000 the standalone after-cost Sharpe ratio has been
  below the market's. If the momentum premium keeps shrinking, the strategy may only reduce risk
  without adding return.
- **Remaining crash risk.** The rule reduces but does not remove crash risk: the worst month was
  {T1.loc['Worst month','CI net']:.1%} and the maximum drawdown {T1.loc['Max drawdown','CI net']:.1%}
  after costs. The indicator can miss the first month of a rebound and can give false signals.
- **Look-ahead and data snooping.** All signals use data up to the previous month only (see the
  point-in-time table in tab 2) and the parameters come from the literature rather than being tuned
  here. But the crash indicator was designed by researchers who already knew the 1932 and 2009
  crashes, so the backtest is not fully out-of-sample and the alpha t-statistic overstates the certainty.
- **Survivorship bias.** Largely mitigated: the portfolios are built from CRSP, which keeps delisted
  firms and their delisting returns, so each date contains every eligible stock rather than only
  today's survivors.
- **Concentration.** The portfolio holds about 1,150 stocks, but its return depends on a single factor,
  and winners and losers can cluster in a few industries, which the French data do not show.
- **Weighting and implementation.** Switch the sidebar to equal-weighted deciles to see that the
  protection relies on large, liquid stocks. The decile returns are paper portfolios: small losers can
  be costly to borrow or be recalled, and the daily portfolios used for the risk forecast are formed on
  a slightly different window.
- **Relative performance.** Because CI is not tied to the market, it can lag strongly rising equity
  markets for long periods, as it has over the last ten years.
""")

# ============================================================================
# TAB 5 — data, method and validation
# ============================================================================
with tab5:
    st.markdown("#### Data")
    for name, src in R["sources"].items():
        st.write(f"- **{name}** — retrieved via {src}")
    st.caption(
        "Source: Kenneth R. French Data Library, Tuck School of Business, Dartmouth College, retrieved "
        "through an API each time the app runs. Returns converted from percent to decimals and "
        "missing-value codes removed; decile returns include dividends. Daily returns are used only for "
        "the risk forecast and the momentum beta. Annualisation: means x 12, standard deviations x "
        "sqrt(12). The Sharpe ratio uses returns in excess of the one-month T-bill. Alpha and beta come "
        "from a CAPM regression of monthly excess returns on the market excess return; alpha is "
        "annualised, beta is not."
    )

    st.markdown("#### Validation against the published baseline")
    st.caption("A self-test: the figures computed in this session are compared against the strategy's "
               "documented results, so any drift in the data or the code is visible immediately.")
    if at_defaults:
        rows = []
        for (measure, strat), target in BASELINE.items():
            live = float(T1.loc[measure, strat])
            tol = 0.0005 if measure in PCT_ROWS else 0.005
            rows.append({"Measure": measure, "Strategy": strat, "Published": target,
                         "This session": live, "Difference": live - target,
                         "Match": "yes" if abs(live - target) <= tol else "CHECK"})
        chk = pd.DataFrame(rows)
        n_ok = int((chk["Match"] == "yes").sum())
        if n_ok == len(chk):
            st.success(f"All {len(chk)} published figures reproduce exactly.")
        else:
            st.warning(f"{n_ok} of {len(chk)} published figures match within tolerance. A mismatch "
                       "normally means the data library has released a month beyond the baseline's "
                       "end date.")
        st.dataframe(chk.style.format({"Published": "{:.4f}", "This session": "{:.4f}",
                                       "Difference": "{:+.4f}"}),
                     use_container_width=True, hide_index=True)
    else:
        st.info("The validation check runs only at the baseline settings. "
                "Use *Reset to baseline* in the sidebar.")

    if not R["T8"].empty:
        st.markdown("#### Independent replication check")
        st.caption("Uncapped weights, 1929-02 to 2025-06, gross of costs: the sample and specification "
                   "of Mellenthin (2025), reproduced here as an external check on this implementation.")
        st.dataframe(R["T8"].round(2), use_container_width=True)

    st.markdown("#### Downloads")
    d = st.columns(4)
    monthly = pd.concat([W.add_prefix("w_"), sig.loc[idx], tot.add_prefix("ret_")], axis=1)
    d[0].download_button("Monthly backtest", monthly.to_csv().encode(), "monthly_backtest.csv", "text/csv")
    d[1].download_button("Performance table", T1.to_csv().encode(), "table1_performance.csv", "text/csv")
    d[2].download_button("Sub-periods", R["T2"].to_csv().encode(), "table2_subperiods.csv", "text/csv")
    d[3].download_button("Cost sensitivity", R["T5"].to_csv().encode(), "table5_costs.csv", "text/csv")

    st.markdown("#### References")
    st.markdown("""
- Barroso, P., & Santa-Clara, P. (2015). Momentum has its moments. *Journal of Financial Economics*, 116(1), 111–120.
- Dierkes, M., & Krupski, J. (2022). Isolating momentum crashes. *Journal of Empirical Finance*, 66, 1–22.
- Jegadeesh, N., & Titman, S. (1993). Returns to buying winners and selling losers. *The Journal of Finance*, 48(1), 65–91.
- Mellenthin, T. (2025). *The momentum strategy and its crashes*. Bachelor's thesis, Goethe University Frankfurt.
- French, K. R. (2026). *Data Library*. Tuck School of Business, Dartmouth College.
""")

st.divider()
st.caption(
    "All results are hypothetical backtests, not the record of an actual fund. CI net is reported after "
    "assumed trading costs but before management fees, stock-borrowing fees and market impact. Past "
    "performance is not a reliable indicator of future results, and nothing here is investment advice. "
    "Data: Kenneth R. French Data Library, Tuck School of Business, Dartmouth College."
)
