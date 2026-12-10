import numpy as np

from bs import bs_price, implied_vol
from heston import heston_call

F, r, T = 100.0, 0.04, 0.5
K = np.array([80.0, 90.0, 100.0, 110.0, 120.0])


def test_black_scholes_limit():
    """With tiny vol of vol and v0 = theta = sigma^2, Heston collapses to Black-Scholes."""
    sigma = 0.2
    heston = heston_call(F, K, T, r, np.array([sigma**2, 2.0, sigma**2, 0.001, -0.5]))
    bs = [bs_price(F * np.exp(-r * T), k, T, r, sigma, "call") for k in K]
    assert np.allclose(heston, bs, atol=5e-3)


def test_no_arbitrage_bounds():
    """A call is worth at least its discounted intrinsic value, at most the discounted forward, and decreases with K."""
    price = heston_call(F, K, T, r, np.array([0.04, 2.0, 0.04, 0.5, -0.7]))
    assert np.all(price >= np.maximum(np.exp(-r * T) * (F - K), 0) - 1e-8)
    assert np.all(price <= np.exp(-r * T) * F)
    assert np.all(np.diff(price) < 0)


def test_negative_rho_gives_downward_skew():
    """With rho < 0, the implied vol of a low strike is higher than that of a high strike."""
    price = heston_call(F, np.array([90.0, 110.0]), T, r, np.array([0.04, 2.0, 0.04, 0.5, -0.7]))
    low, high = (implied_vol(p, F * np.exp(-r * T), k, T, r, "call") for p, k in zip(price, (90.0, 110.0)))
    assert low > high
