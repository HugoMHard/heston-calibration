import numpy as np

# Gauss-Legendre nodes on [0, U] for the Fourier integrals
U = 200.0
_x, _w = np.polynomial.legendre.leggauss(256)
U_NODES = 0.5 * U * (_x + 1)
U_WEIGHTS = 0.5 * U * _w


def _char_func(u: np.ndarray, T: float, params: np.ndarray) -> np.ndarray:
    """Characteristic function of ln(S_T / F) under Heston (Albrecher et al. form, which avoids the 'Heston trap')."""
    v0, kappa, theta, xi, rho = params
    b = kappa - rho * xi * 1j * u
    d = np.sqrt(b**2 + xi**2 * (1j * u + u**2))
    g = (b - d) / (b + d)
    e = np.exp(-d * T)
    C = kappa * theta / xi**2 * ((b - d) * T - 2 * np.log((1 - g * e) / (1 - g)))
    D = (b - d) / xi**2 * (1 - e) / (1 - g * e)
    return np.exp(C + D * v0)


def heston_call(F: float, K: np.ndarray, T: float, r: float, params: np.ndarray) -> np.ndarray:
    """Heston price of European calls with forward F and strikes K. params = (v0, kappa, theta, xi, rho).

    C = exp(-rT) * (F * P1 - K * P2), with P1 and P2 given by Fourier integrals. Puts follow from put-call parity.
    """
    k = np.log(np.asarray(K) / F)[:, None]
    u = U_NODES[None, :]
    P2 = 0.5 + (np.exp(-1j * u * k) * _char_func(u, T, params) / (1j * u)).real @ U_WEIGHTS / np.pi
    P1 = 0.5 + (np.exp(-1j * u * k) * _char_func(u - 1j, T, params) / (1j * u)).real @ U_WEIGHTS / np.pi
    return np.exp(-r * T) * (F * P1 - np.asarray(K) * P2)
