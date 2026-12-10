from math import exp, log, sqrt

from scipy.optimize import brentq
from scipy.stats import norm

normal_cdf = norm.cdf


def bs_price(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
    """Black-Scholes price of a European call or put. T is in years, sigma and r are annual."""
    d_plus: float = (log(S / K) + (r + sigma**2 / 2) * T) / (sigma * sqrt(T))
    d_minus: float = d_plus - sigma * sqrt(T)

    if option_type == "call":
        return S * normal_cdf(d_plus) - K * exp(-r * T) * normal_cdf(d_minus)
    if option_type == "put":
        return K * exp(-r * T) * normal_cdf(-d_minus) - S * normal_cdf(-d_plus)
    raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")


def implied_vol(price: float, S: float, K: float, T: float, r: float, option_type: str) -> float:
    """Volatility sigma such that bs_price(sigma) == price, searched in [1%, 300%]."""
    lo, hi = 0.01, 3.0

    def f(sigma: float) -> float:
        return bs_price(S, K, T, r, sigma, option_type) - price

    if f(lo) * f(hi) > 0:
        raise ValueError(f"price {price} is not reachable with sigma in [{lo}, {hi}]")
    return brentq(f, lo, hi)


if __name__ == "__main__":
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
    for option_type in ("call", "put"):
        price = bs_price(S, K, T, r, sigma, option_type)
        iv = implied_vol(price, S, K, T, r, option_type)
        print(f"{option_type}: price={price:.4f}  implied vol={iv:.4f}  (input sigma={sigma})")
