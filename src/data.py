"""Download, clean and compute implied volatilities for an option chain.

Output: a table (expiry, T, F, df, strike, cp, mid, iv, logm) ready for the smile
plot and for the Heston calibration.
"""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from bs import implied_vol

DATA = Path(__file__).resolve().parent.parent / "data"
TICKERS = ["SPY", "QQQ", "IWM"]  # tried in order until one gives enough clean options
MIN_OPTIONS = 100


def download(ticker, today=None):
    """Full chain (calls + puts, all expiries), saved with the date in data/."""
    today = today or date.today().isoformat()
    path = DATA / f"{ticker}_{today}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    t = yf.Ticker(ticker)
    rows = []
    for exp in t.options:
        ch = t.option_chain(exp)
        for cp, df in ((1, ch.calls), (-1, ch.puts)):
            rows.append(df.assign(expiry=exp, cp=cp))
    raw = pd.concat(rows, ignore_index=True)
    raw["spot"] = t.fast_info["last_price"]
    raw["snap"] = today
    DATA.mkdir(exist_ok=True)
    raw.to_parquet(path)
    return raw


def forward_and_discount(g, spot):
    """Put-call parity: C - P = df*F - df*K, a straight line in K (slope -df, intercept df*F)."""
    p = g.pivot(index="strike", columns="cp", values="mid").dropna()
    p = p[np.abs(p.index / spot - 1) < 0.05]  # strikes close to the money
    if len(p) < 5:
        return None
    slope, intercept = np.polyfit(p.index, p[1] - p[-1], 1)
    return -intercept / slope, -slope  # F, df


def clean(raw, min_days=14, max_days=365):
    """Drop bad quotes, compute F and implied vol. Prints how many options are kept."""
    raw = raw.copy()
    raw["mid"] = (raw.bid + raw.ask) / 2
    raw["T"] = (pd.to_datetime(raw.expiry) - pd.to_datetime(raw.snap)).dt.days / 365
    n0 = len(raw)
    ok = (raw.bid > 0) & ((raw.ask - raw.bid) / raw.mid <= 0.20) & (raw.openInterest > 0)
    ok &= raw["T"].between(min_days / 365, max_days / 365)
    raw = raw[ok]
    out = []
    for exp, g in raw.groupby("expiry"):
        fd = forward_and_discount(g, g.spot.iloc[0])
        if fd is None:
            continue
        F, df = fd
        # out-of-the-money options only (puts below F, calls above): American early exercise is negligible
        g = g[(g.cp == np.where(g.strike < F, -1, 1)) & g.strike.between(0.8 * F, 1.2 * F)]
        iv = [implied_vol(r.mid, F, r.strike, r["T"], r.cp, df) for _, r in g.iterrows()]
        g = g.assign(F=F, df=df, iv=iv, logm=np.log(g.strike / F)).sort_values("strike")
        # isolated spikes are bad quotes: drop points more than 2 vol points away from their neighbours
        med = g.iv.rolling(5, center=True, min_periods=1).median()
        out.append(g[(g.iv - med).abs() < 0.02])
    res = pd.concat(out).dropna(subset=["iv"]) if out else pd.DataFrame()
    print(f"{n0} raw options -> {len(res)} kept, {res.expiry.nunique() if len(res) else 0} expiries")
    cols = ["expiry", "T", "F", "df", "strike", "cp", "mid", "iv", "logm"]
    return res[cols].reset_index(drop=True) if len(res) else res


def load_clean(tickers=TICKERS):
    """First underlying that gives enough clean options."""
    for tk in tickers:
        try:
            res = clean(download(tk))
        except Exception as e:  # network error, ticker without options...
            print(f"{tk}: failed ({e})")
            continue
        if len(res) >= MIN_OPTIONS:
            res.attrs["ticker"] = tk
            return res
        print(f"{tk}: only {len(res)} clean options, trying the next ticker")
    raise RuntimeError("No usable option chain")
