import numpy as np


def heston_mc_call(
    S0: float,
    K: float,
    T: float,
    r: float,
    carry: float,
    params: np.ndarray,
    barrier: float = 0.0,
    n_paths: int = 200_000,
    steps_per_year: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """Monte Carlo price and standard error of a European call under Heston, knocked out if S touches barrier.

    barrier = 0 gives the plain call. The spot drifts at `carry` (r minus dividends) so that E[S_T] = S0 * exp(carry * T).
    Euler scheme with full truncation, antithetic draws, barrier monitored at every step.
    steps_per_year = 1000 by default: with a strongly violated Feller condition, 252 steps leave a visible upward bias.
    """
    v0, kappa, theta, xi, rho = params
    n_steps = max(1, round(steps_per_year * T))
    dt = T / n_steps
    half = n_paths // 2

    rng = np.random.default_rng(seed)
    x = np.full(2 * half, np.log(S0))
    v = np.full(2 * half, v0)
    log_barrier = np.log(barrier) if barrier > 0 else -np.inf
    alive = np.ones(2 * half, dtype=bool)

    for _ in range(n_steps):
        z = rng.standard_normal((2, half))
        z = np.concatenate([z, -z], axis=1)  # antithetic: each draw is mirrored
        z_v = z[1]
        z_s = rho * z_v + np.sqrt(1 - rho**2) * z[0]
        vp = np.maximum(v, 0.0)
        x += (carry - 0.5 * vp) * dt + np.sqrt(vp * dt) * z_s
        v += kappa * (theta - vp) * dt + xi * np.sqrt(vp * dt) * z_v
        alive &= x > log_barrier

    payoff = np.exp(-r * T) * np.maximum(np.exp(x) - K, 0.0) * alive
    pairs = (payoff[:half] + payoff[half:]) / 2  # average each draw with its mirror, then use the pairs as independent samples
    return float(pairs.mean()), float(pairs.std(ddof=1) / np.sqrt(half))
