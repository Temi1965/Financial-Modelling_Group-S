# Crash-Managed Momentum — Group S

**2270 Financial Modeling – Group Assignment**

**Live app:** https://financial-modellinggroup-s-lwenaruzclrbmodttxekmm.streamlit.app/

## What the project is

Momentum strategies buy the US stocks that rose most over the past year and short-sell those that fell most. They have paid well over almost a century, but they suffer rare, violent crashes, usually when the market rebounds after a bear market.

We backtest three versions on data from the Kenneth R. French Data Library (February 1929 to the latest month), all after trading costs, and compare them with holding the US stock market:

| Code | Strategy | Rule |
|---|---|---|
| **MOM** | Plain momentum | Long the winner decile, short the loser decile |
| **CVOL** | Constant-volatility momentum | MOM, scaled to a 12 % target volatility |
| **CI** | Crash-indicator momentum (our product) | CVOL, but the position is reversed when a crash warning is on; exposure capped at 1.5× |

**Key message:** CI is a way to hold momentum without its crashes. Over the full history it beats the market after costs, with a much smaller worst fall. Since 2000, CI roughly matched the market before costs, but it trades a lot, so trading costs push it below the market after costs.

## Files

| File | What it is |
|---|---|
| `Group S_Momentum_Strategy_Final.ipynb` | The backtest notebook: every table and figure of the report |
| `app.py` | The interactive Streamlit app (change the settings and see the results update) |
| `.streamlit/config.toml` | The app's light and dark themes |
| `requirements.txt` | Python packages for the app |

## How to run the notebook

**Google Colab (easiest):** open [colab.research.google.com](https://colab.research.google.com), choose *File → Upload notebook*, select `Group S_Momentum_Strategy_Final.ipynb`, then *Runtime → Run all*. The data are downloaded automatically; no data files are needed.

**Locally (VS Code or Jupyter):** use Python 3.10 or newer, run the first cell (it installs `pandas-datareader` and `jinja2`), restart the kernel, then run all cells. `pandas`, `numpy`, `matplotlib` and `requests` must also be installed.

## How to run the app locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
