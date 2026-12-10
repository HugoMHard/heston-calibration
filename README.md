# Heston calibration on SPY options

Black-Scholes assumes a constant volatility; the market contradicts it (the "smile"). This project calibrates the **Heston** stochastic-volatility model on SPY options, then shows that it changes the price of a barrier product.

| Result | Value |
| --- | --- |
| Options used | 1,954 across 17 expirations (snapshot of 9 Dec 2026) |
| Calibration error | **0.84 volatility point** (RMSE) |
| Price-volatility correlation ρ | **−0.74** |
| Down-and-out call, 90 % barrier, Heston vs Black-Scholes | **−4.9 %** |

The step-by-step work, with the choices made and the charts, is in [notebooks/results.ipynb](notebooks/results.ipynb).

## Data

- Source: SPY option chains via `yfinance`, frozen as parquet in `data/` (one file per day: Yahoo only gives the current state).
- Option price = **mid** `(bid + ask) / 2`.
- Filters (starting assumptions): bid > 0, bid-ask spread ≤ 20 % of the mid, strike between 80 % and 120 % of the price, maturity between 2 weeks and 1 year, **out-of-the-money** options only.

| Step | Rows left |
| --- | --- |
| Raw | 9,757 |
| bid > 0 | 9,033 |
| spread ≤ 20 % | 8,256 |
| strike 80–120 % | 5,621 |
| OTM, 14 to 365 days, implied vol computable | 1,954 |

## Method

1. **Implied volatility**: the σ that gives back the observed price in Black-Scholes (`brentq`, σ between 1 % and 300 %).
2. **Forward F** per expiration, from put-call parity `F = K + e^(rT)(C − P)`, estimated on strikes within ±5 % of spot. The rate r is the US 13-week T-bill (`^IRX`). Also estimating r from the slope of C − P gave absurd rates (−4 % to −20 %): the slope is poorly determined and distorted by options far from the money.
3. **Heston**:
   `dS = rS dt + √v S dW¹`, `dv = κ(θ − v) dt + ξ√v dW²`, `corr(dW¹, dW²) = ρ`.
   Semi-closed price `C = e^(−rT)(F·P₁ − K·P₂)`, with `P_j = ½ + (1/π)∫ Re[e^(−iu ln(K/F)) φ_j(u)/(iu)] du` and the characteristic function in the form of Albrecher et al. (no jump of the complex logarithm).
4. **Calibration**: `least_squares` with bounds, several random starts, all maturities together. Price errors are divided by vega (≈ implied-vol errors); the final RMSE is measured in volatility.
5. **Monte Carlo**: Euler scheme with full truncation, antithetic draws, 1,000 steps per year; Black-Scholes = the same engine with ξ = 0 and the same random numbers.

## Results

**The SPY smile**: implied volatility is much higher for low strikes, and the slope flattens with maturity.

![smile](figures/smile.png)

**Calibrated Heston against the market**, for four maturities:

![fit](figures/heston_fit.png)

| v₀ | κ | θ | ξ | ρ | RMSE (vol points) |
| --- | --- | --- | --- | --- | --- |
| 0.042 | 11.6 | 0.046 | 2.21 | −0.74 | 0.84 |

**Stability.** Three calibrations with different seeds give the same parameter set. On another day (7 Dec), we get ρ = −0.76, θ = 0.048, ξ = 2.09, κ = 10.3 and an RMSE of 0.79: only v₀ moves (0.051 against 0.042), which is expected since it follows the current volatility level.

**Down-and-out call** (strike = forward, 295-day maturity, 200,000 paths):

| Product | Black-Scholes | Heston | Gap |
| --- | --- | --- | --- |
| Vanilla call | 48.55 ± 0.14 | 48.02 ± 0.12 | −1.1 % |
| Barrier 90 % | 43.98 ± 0.14 | 41.81 ± 0.12 | **−4.9 %** |
| Barrier 80 % | 48.47 ± 0.14 | 47.34 ± 0.12 | −2.3 % |
| Barrier 70 % | 48.55 ± 0.14 | 47.96 ± 0.12 | −1.2 % |

With ρ < 0, large falls are more likely under Heston: the call is knocked out more often, hence cheaper. Black-Scholes underestimates this risk, especially when the barrier is close. The −1.1 % gap on the vanilla call comes from the calibration (Heston reproduces the at-the-money vol to within one point): it is the baseline to subtract to isolate the barrier's own effect.

## Limitations

- **A single day of market data** for the calibration; stability is checked on two days only.
- **Extreme parameters**: κ ≈ 11.6 and ξ ≈ 2.2 are outside typical equity values (κ from 0.5 to 5, ξ from 0.2 to 1.5), and the Feller condition (2κθ > ξ²) is strongly violated (1.07 against 4.87). They reproduce the very steep slope of short expirations with a single parameter set. The Monte Carlo accounts for it: at 252 steps/year the call price was 3 to 5 standard errors too high, at 1,000 steps/year the gap falls below 1.5.
- **American options** treated as European (OTM options are kept to limit the bias).
- **A single rate** (13 weeks) for all maturities.
- **Barrier** monitored at every simulation step (≈ 4 times a day), more often than the daily close of a real contract: knock-out probability slightly overstated.
- Monte Carlo validation done on the European call only.

## Possible improvements

Local-stochastic volatility (Dupire + leverage factor, on an arbitrage-free SVI surface); Andersen's QE scheme for the variance; autocall; a calibrated rate curve.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/data.py      # downloads today's snapshot into data/ (preferably with the market open)
pytest                  # Heston and Monte Carlo tests
```

`data/` is not versioned. The notebook reads the `2026-12-09` snapshot (variable `DAY`): to rerun it, download a snapshot with `src/data.py` during market hours and adjust `DAY`.

## Structure

```text
src/
  data.py        download, cleaning, forward, market implied volatility
  bs.py          Black-Scholes and implied volatility
  heston.py      characteristic function and semi-closed price
  calibrate.py   calibration
  mc.py          Monte Carlo, barrier call
tests/           Heston (Black-Scholes limit, bounds, skew) and Monte Carlo
notebooks/       results.ipynb: the reasoning step by step
figures/         charts used in this README
```
