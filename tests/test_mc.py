import numpy as np

from heston import heston_call
from mc import heston_mc_call

S0, r, carry, T = 100.0, 0.042, 0.034, 0.25
PARAMS = np.array([0.042, 11.58, 0.046, 2.207, -0.74])  # calibrated on SPY, Feller condition violated


def test_mc_call_matches_fourier_price():
    """The Monte Carlo call lies within 3 standard errors of the semi-closed Heston price."""
    F = S0 * np.exp(carry * T)
    for K in (90.0, 100.0, 110.0):
        reference = heston_call(F, np.array([K]), T, r, PARAMS)[0]
        price, std_err = heston_mc_call(S0, K, T, r, carry, PARAMS, n_paths=100_000)
        assert abs(price - reference) < 3 * std_err


def test_barrier_lowers_the_price():
    """Knocking out can only remove payoffs, so a barrier call is cheaper than the plain call."""
    plain, _ = heston_mc_call(S0, 100.0, T, r, carry, PARAMS, n_paths=20_000)
    barrier, _ = heston_mc_call(S0, 100.0, T, r, carry, PARAMS, barrier=90.0, n_paths=20_000)
    assert barrier < plain
