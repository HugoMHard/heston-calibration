# Download the full SPY option chain once per day and keep it frozen on disk as parquet.

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from bs import implied_vol

DATA_DIR: Path = Path(__file__).resolve().parents[1] / "data"


def get_option_chain(ticker: str, date: str | None = None, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Return the raw option chain: from data/<ticker>_<date>.parquet if saved, else (today only) from yfinance.

    date (YYYY-MM-DD) reloads a saved snapshot; without it, today's chain is used.
    """

    today = date or pd.Timestamp.now().strftime("%Y-%m-%d")
    path = data_dir / f"{ticker}_{today}.parquet"

    if path.exists():
        return pd.read_parquet(path)
    if date:
        raise FileNotFoundError(f"no saved snapshot for {ticker} on {date}")

    t: yf.Ticker = yf.Ticker(ticker)

    spot = float(t.fast_info["lastPrice"])
    frames: list[pd.DataFrame] = []

    for expiry in t.options:
        chain = t.option_chain(expiry)
        for side, sign in ((chain.calls, 1), (chain.puts, -1)):
            frames.append(side.assign(expiration=expiry, type=sign))

    df = pd.concat(frames, ignore_index=True).assign(spot=spot, download_date=today)

    data_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)

    return df


def clean_option_chain(df: pd.DataFrame) -> pd.DataFrame:
    """Keep quotes with a bid, a bid-ask spread of at most 20% of the mid, and a strike within 80-120% of spot. Adds mid."""
    df = df[df["bid"] > 0].assign(mid=lambda d: (d["bid"] + d["ask"]) / 2)
    df = df[(df["ask"] - df["bid"]) / df["mid"] <= 0.2]
    df = df[(df["strike"] >= 0.8 * df["spot"]) & (df["strike"] <= 1.2 * df["spot"])]
    return df

def risk_free_rate(date: str | None = None) -> float:
    """US 13-week T-bill yield (^IRX) as an annual decimal rate, as of date (latest close if None)."""
    end = pd.Timestamp(date) + pd.Timedelta(days=1) if date else None
    start = end - pd.Timedelta(days=10) if date else None
    return float(yf.Ticker("^IRX").history(start=start, end=end)["Close"].dropna().iloc[-1]) / 100


def forward_by_expiry(df: pd.DataFrame, r: float, band: float = 0.05) -> pd.Series:
    """Forward per expiration from put-call parity, F = K + exp(rT) * (C - P), median over strikes within band of spot.

    Near the money, F barely depends on r, and deep in-the-money quotes (early exercise, wide spreads) are left out.
    """
    calls = df[df["type"] == 1]
    puts = df[df["type"] == -1]
    pairs = calls.merge(puts, on=["expiration", "strike"], suffixes=("_call", "_put"))
    pairs = pairs[(pairs["strike"] - pairs["spot_call"]).abs() <= band * pairs["spot_call"]]

    T = (pd.to_datetime(pairs["expiration"]) - pd.to_datetime(pairs["download_date_call"])).dt.days / 365
    F = pairs["strike"] + np.exp(r * T) * (pairs["mid_call"] - pairs["mid_put"])
    return F[T > 0].groupby(pairs["expiration"]).median()


def implied_vol_table(df: pd.DataFrame, F: pd.Series, r: float, min_days: int = 14, max_days: int = 365) -> pd.DataFrame:
    """Implied vol of out-of-the-money options (calls with K >= F, puts with K < F) from mid prices.

    Adds T, F, logm = ln(K/F) and iv. Options priced outside the solver's vol range are dropped.
    """
    T = (pd.to_datetime(df["expiration"]) - pd.to_datetime(df["download_date"])).dt.days / 365
    out = df.assign(T=T, F=df["expiration"].map(F))
    out = out[(out["T"] * 365 >= min_days) & (out["T"] * 365 <= max_days)]
    out = out[((out["type"] == 1) & (out["strike"] >= out["F"])) | ((out["type"] == -1) & (out["strike"] < out["F"]))]

    def iv(row: pd.Series) -> float:
        side = "call" if row["type"] == 1 else "put"
        try:
            return implied_vol(row["mid"], row["F"] * np.exp(-r * row["T"]), row["strike"], row["T"], r, side)
        except ValueError:
            return np.nan

    out = out.assign(iv=out.apply(iv, axis=1), logm=np.log(out["strike"] / out["F"]))
    return out.dropna(subset=["iv"])


if __name__ == "__main__":
    raw = get_option_chain("SPY")
    clean = clean_option_chain(raw)
    print(f"rows raw: {len(raw)}  clean: {len(clean)}")
    print(f"expirations kept: {clean['expiration'].nunique()}")
    r = risk_free_rate()
    F = forward_by_expiry(clean, r)
    print(f"r: {r:.4f}  forwards: {len(F)}")
    table = implied_vol_table(clean, F, r)
    print(f"options with implied vol: {len(table)}  expirations: {table['expiration'].nunique()}")
    print(table["iv"].describe().round(3).to_string())
