import numpy as np
import pytest

from bs import bs_price, implied_vol


def test_known_value():
    # F=K=100, T=1, sigma=20%, sans actualisation : 100 * (2 N(0.1) - 1)
    assert bs_price(100, 100, 1, 0.2, 1) == pytest.approx(7.9656, abs=1e-4)


def test_put_call_parity():
    F, K, T, s, df = 105, 98, 0.5, 0.3, 0.98
    c, p = bs_price(F, K, T, s, 1, df), bs_price(F, K, T, s, -1, df)
    assert c - p == pytest.approx(df * (F - K))


@pytest.mark.parametrize("cp", [1, -1])
@pytest.mark.parametrize("sigma", [0.05, 0.2, 0.8, 2.0])
def test_implied_vol_roundtrip(sigma, cp):
    price = bs_price(100, 110, 0.7, sigma, cp, 0.99)
    assert implied_vol(price, 100, 110, 0.7, cp, 0.99) == pytest.approx(sigma, abs=1e-6)


def test_implied_vol_arbitrage_price_is_nan():
    assert np.isnan(implied_vol(0.0, 100, 100, 1, 1))
