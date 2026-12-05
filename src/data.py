"""Téléchargement, nettoyage et volatilité implicite d'une chaîne d'options.

Sortie : un tableau (expiry, T, F, K, cp, mid, iv, logm) prêt pour le smile
et pour la calibration de Heston.
"""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from bs import implied_vol

DATA = Path(__file__).resolve().parent.parent / "data"
TICKERS = ["SPY", "QQQ", "IWM"]  # essayés dans l'ordre jusqu'à avoir assez d'options
MIN_OPTIONS = 100


def download(ticker, today=None):
    """Chaîne complète (calls + puts, toutes échéances), sauvegardée datée dans data/."""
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
    """Parité call-put : C - P = df*F - df*K, donc une droite en K : pente -df, ordonnée df*F."""
    p = g.pivot(index="strike", columns="cp", values="mid").dropna()
    p = p[np.abs(p.index / spot - 1) < 0.05]  # strikes proches de la monnaie
    if len(p) < 5:
        return None
    slope, intercept = np.polyfit(p.index, p[1] - p[-1], 1)
    return -intercept / slope, -slope  # F, df


def clean(raw, min_days=14, max_days=365):
    """Filtre les données sales, calcule F et la vol implicite. Affiche ce qui est supprimé."""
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
        # options hors de la monnaie seulement : puts sous F, calls au-dessus
        g = g[(g.cp == np.where(g.strike < F, -1, 1)) & g.strike.between(0.8 * F, 1.2 * F)]
        iv = [implied_vol(r.mid, F, r.strike, r["T"], r.cp, df) for _, r in g.iterrows()]
        g = g.assign(F=F, df=df, iv=iv, logm=np.log(g.strike / F)).sort_values("strike")
        # pics isolés = cotations douteuses : on retire les points à plus de 2 pts de vol de leurs voisins
        med = g.iv.rolling(5, center=True, min_periods=1).median()
        out.append(g[(g.iv - med).abs() < 0.02])
    res = pd.concat(out).dropna(subset=["iv"]) if out else pd.DataFrame()
    print(f"{n0} options brutes -> {len(res)} gardées, {res.expiry.nunique() if len(res) else 0} échéances")
    cols = ["expiry", "T", "F", "df", "strike", "cp", "mid", "iv", "logm"]
    return res[cols].reset_index(drop=True) if len(res) else res


def load_clean(tickers=TICKERS):
    """Premier sous-jacent qui donne assez d'options propres."""
    for tk in tickers:
        try:
            res = clean(download(tk))
        except Exception as e:  # réseau, ticker sans options...
            print(f"{tk}: échec ({e})")
            continue
        if len(res) >= MIN_OPTIONS:
            res.attrs["ticker"] = tk
            return res
        print(f"{tk}: seulement {len(res)} options propres, on essaie le suivant")
    raise RuntimeError("Aucune chaîne d'options exploitable")
