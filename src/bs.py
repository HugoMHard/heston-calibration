"""Black-Scholes written with the forward F and the discount factor df = e^{-rT}.

Working with F absorbs interest rates and dividends: we do not need to know them.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def bs_price(F, K, T, sigma, cp, df=1.0):
    """Price of a European call (cp=1) or put (cp=-1)."""
    s = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * s**2) / s
    d2 = d1 - s
    return df * cp * (F * norm.cdf(cp * d1) - K * norm.cdf(cp * d2))


def implied_vol(price, F, K, T, cp, df=1.0):
    """Volatility that gives back `price` in Black-Scholes (nan if none exists)."""
    f = lambda s: bs_price(F, K, T, s, cp, df) - price
    try:
        return brentq(f, 0.01, 3.0)  # 1% to 300%
    except ValueError:  # price outside the no-arbitrage bounds
        return np.nan
