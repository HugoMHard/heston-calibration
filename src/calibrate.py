import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import norm

from bs import implied_vol
from heston import heston_call

# params = (v0, kappa, theta, xi, rho)
LOWER = np.array([1e-4, 0.01, 1e-4, 0.01, -0.999])
UPPER = np.array([1.0, 20.0, 1.0, 3.0, 0.999])


def _prices(params: np.ndarray, table: pd.DataFrame, r: float) -> np.ndarray:
    """Heston price of every option in the table: calls directly, puts by put-call parity."""
    prices = np.empty(len(table))
    for _, idx in table.groupby("expiration").indices.items():
        g = table.iloc[idx]
        F, T, K = g["F"].iloc[0], g["T"].iloc[0], g["strike"].to_numpy()
        call = heston_call(F, K, T, r, params)
        prices[idx] = np.where(g["type"].to_numpy() == 1, call, call - np.exp(-r * T) * (F - K))
    return prices


def calibrate(table: pd.DataFrame, r: float, n_starts: int = 8, seed: int = 0) -> np.ndarray:
    """Fit (v0, kappa, theta, xi, rho) to the market prices; the best of n_starts random starts is returned.

    Price errors are divided by the market vega, so they approximate implied-vol errors without inverting prices at each step.
    """
    F, K, T, iv = (table[c].to_numpy() for c in ("F", "strike", "T", "iv"))
    d1 = (np.log(F / K) + iv**2 * T / 2) / (iv * np.sqrt(T))
    vega = np.exp(-r * T) * F * norm.pdf(d1) * np.sqrt(T)
    mid = table["mid"].to_numpy()

    def residuals(params: np.ndarray) -> np.ndarray:
        return (_prices(params, table, r) - mid) / vega

    rng = np.random.default_rng(seed)
    fits = [
        least_squares(residuals, rng.uniform([0.01, 0.5, 0.01, 0.1, -0.9], [0.1, 5.0, 0.1, 1.5, -0.1]), bounds=(LOWER, UPPER))
        for _ in range(n_starts)
    ]
    return min(fits, key=lambda fit: fit.cost).x


def model_vols(params: np.ndarray, table: pd.DataFrame, r: float) -> np.ndarray:
    """Implied vol of the Heston prices, in the same form as the market table (NaN if not invertible)."""
    vols = []
    for price, F, K, T, side in zip(_prices(params, table, r), table["F"], table["strike"], table["T"], table["type"]):
        try:
            vols.append(implied_vol(price, F * np.exp(-r * T), K, T, r, "call" if side == 1 else "put"))
        except ValueError:
            vols.append(np.nan)
    return np.array(vols)
