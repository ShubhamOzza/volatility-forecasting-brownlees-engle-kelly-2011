"""Section 3.5: what a difference in average QL loss means for volatility, VaR and option prices.

With true daily volatility s, a forecast x scores QL = s^2/x^2 - log(s^2/x^2) - 1. Setting that equal to an average
loss gives two forecasts, one too low and one too high. Moving from GARCH's pair to TARCH's pair shrinks the error
|x - s| by the "error reduction", and the same is computed for the 1% VaR and a one-day at-the-money call.
"""
from __future__ import annotations

import math

from scipy.optimize import brentq
from scipy.stats import norm


def implied_forecasts(avg_loss: float, s: float) -> tuple[float, float]:
    f = lambda x: s ** 2 / x ** 2 - math.log(s ** 2 / x ** 2) - 1 - avg_loss  # noqa: E731
    return brentq(f, 1e-6, s), brentq(f, s, 10 * s)


def black_scholes_call(sigma_annual: float, rate: float, ttm: float, spot: float = 1.0, strike: float = 1.0) -> float:
    v = sigma_annual * math.sqrt(ttm)
    d1 = (math.log(spot / strike) + (rate + sigma_annual ** 2 / 2) * ttm) / v
    return spot * norm.cdf(d1) - strike * math.exp(-rate * ttm) * norm.cdf(d1 - v)


def translate(loss_garch: float, loss_tarch: float, s: float, var_level: float, bs: dict) -> dict:
    """Implied forecasts and the three error reductions (%), for the under- and over-estimate."""
    xg, xt = implied_forecasts(loss_garch, s), implied_forecasts(loss_tarch, s)
    ttm = bs["ttm_days"] / bs["year_days"]
    ann = math.sqrt(bs["year_days"])

    def var(x):
        return norm.ppf(var_level, 0, x)

    def call(x):
        return black_scholes_call(x * ann, bs["rate"], ttm, bs["spot"], bs["strike"])

    out = {"x_garch_under": xg[0], "x_garch_over": xg[1], "x_tarch_under": xt[0], "x_tarch_over": xt[1]}
    for i, side in enumerate(("under", "over")):
        out[f"vol_reduction_{side}"] = 100 * (1 - (xt[i] - s) / (xg[i] - s))
        out[f"var_reduction_{side}"] = 100 * (1 - (var(xt[i]) - var(s)) / (var(xg[i]) - var(s)))
        out[f"bs_reduction_{side}"] = 100 * (1 - (call(xt[i]) - call(s)) / (call(xg[i]) - call(s)))
    return out
