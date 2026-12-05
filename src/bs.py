"""Black-Scholes écrit avec le forward F et le facteur d'actualisation df = e^{-rT}.

Travailler avec F absorbe taux et dividendes : pas besoin de les connaître.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def bs_price(F, K, T, sigma, cp, df=1.0):
    """Prix d'un call (cp=1) ou d'un put (cp=-1) européen."""
    s = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * s**2) / s
    d2 = d1 - s
    return df * cp * (F * norm.cdf(cp * d1) - K * norm.cdf(cp * d2))


def implied_vol(price, F, K, T, cp, df=1.0):
    """Volatilité qui redonne `price` dans Black-Scholes (nan si introuvable)."""
    f = lambda s: bs_price(F, K, T, s, cp, df) - price
    try:
        return brentq(f, 0.01, 3.0)  # 1% à 300%
    except ValueError:  # prix hors des bornes d'arbitrage
        return np.nan
