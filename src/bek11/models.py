"""The five volatility models of Section 2.2: estimation and multi-step variance forecasts.

GARCH, TARCH, EGARCH and APARCH use the arch package. arch has no NGARCH, so its likelihood is written out here
with a numba-compiled variance filter. All models have a zero mean, as in the paper's equation (1).

    GARCH   h(t+1) = w + a r(t)^2 + b h(t)
    TARCH   h(t+1) = w + (a + g 1[r(t) < 0]) r(t)^2 + b h(t)
    EGARCH  ln h(t+1) = w + a (|e(t)| - E|e(t)|) + g e(t) + b ln h(t)
    APARCH  h(t+1)^(d/2) = w + a (|r(t)| - g r(t))^d + b h(t)^(d/2)
    NGARCH  h(t+1) = w + a (r(t) + g)^2 + b h(t)
"""
from __future__ import annotations

import math

import numpy as np
from arch import arch_model
from numba import njit
from scipy.optimize import minimize

SPECS = {
    "GARCH": dict(vol="GARCH", p=1, o=0, q=1),
    "TARCH": dict(vol="GARCH", p=1, o=1, q=1),
    "EGARCH": dict(vol="EGARCH", p=1, o=1, q=1),
    "APARCH": dict(vol="APARCH", p=1, o=1, q=1),
}
ARCH_DIST = {"normal": "normal", "t": "t"}
MAX_H = 22


# ---------------------------------------------------------------- NGARCH (Engle 1990), written out by hand

@njit(cache=True)
def ngarch_filter(x, w, a, b, g, h0):
    """h[0] = h0 and h[t+1] = w + a (x[t] + g)^2 + b h[t]; h[t] is the variance of x[t] given x[:t]."""
    n = x.shape[0]
    h = np.empty(n + 1)
    h[0] = h0
    for t in range(n):
        h[t + 1] = w + a * (x[t] + g) ** 2 + b * h[t]
    return h


@njit(cache=True)
def _ngarch_nll(p, x, h0, use_t):
    w, a, b, g = p[0], p[1], p[2], p[3]
    if w <= 0.0 or a < 0.0 or b < 0.0 or a + b >= 0.9999:
        return 1e12
    nu = 0.0
    if use_t:
        nu = p[4]
        if nu <= 2.05 or nu > 200.0:
            return 1e12
    h = ngarch_filter(x, w, a, b, g, h0)
    s = 0.0
    if use_t:
        c = math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(math.pi * (nu - 2))
        for t in range(x.shape[0]):
            s -= c - 0.5 * math.log(h[t]) - (nu + 1) / 2 * math.log(1 + x[t] ** 2 / (h[t] * (nu - 2)))
    else:
        for t in range(x.shape[0]):
            s += 0.5 * (math.log(2 * math.pi) + math.log(h[t]) + x[t] ** 2 / h[t])
    return s


def ngarch_fit(x: np.ndarray, dist: str = "normal", start: np.ndarray | None = None) -> np.ndarray:
    """Maximum likelihood for NGARCH. Returns [w, a, b, g] or [w, a, b, g, nu]. h0 is the sample variance."""
    use_t = dist == "t"
    h0 = float(np.mean(x ** 2))
    if start is None:
        start = np.array([0.02, 0.06, 0.90, -0.5] + ([8.0] if use_t else []))
    res = minimize(_ngarch_nll, np.asarray(start, float), args=(x, h0, use_t), method="Nelder-Mead",
                   options={"maxiter": 6000, "xatol": 1e-7, "fatol": 1e-7})
    return res.x


def ngarch_forecast(x: np.ndarray, params: np.ndarray, start: int, horizon: int = MAX_H) -> np.ndarray:
    """Variance forecasts 1..horizon days ahead from the close of every day start..len(x)-1."""
    w, a, b, g = params[:4]
    h0 = float(np.mean(x[:start + 1] ** 2))       # the same starting variance the fit used (data up to the refit day)
    h = ngarch_filter(x, w, a, b, g, h0)
    n0 = len(x) - start
    out = np.empty((n0, horizon))
    cur = h[start + 1:len(x) + 1].copy()
    for k in range(horizon):
        out[:, k] = cur
        cur = w + a * g ** 2 + (a + b) * cur      # E[(r + g)^2 | h] = h + g^2
    return out


# ---------------------------------------------------------------- the four arch-package models

def fit(model: str, x: np.ndarray, dist: str = "normal", start: np.ndarray | None = None) -> np.ndarray:
    """Gaussian (or Student t) maximum likelihood on the returns x; start is the previous refit's estimate."""
    if model == "NGARCH":
        return ngarch_fit(x, dist, start)
    am = arch_model(x, mean="Zero", dist=ARCH_DIST[dist], **SPECS[model])
    res = am.fit(disp="off", starting_values=start, show_warning=False, options={"maxiter": 1000})
    return np.asarray(res.params, float)


def param_names(model: str, dist: str = "normal") -> list[str]:
    if model == "NGARCH":
        return ["omega", "alpha", "beta", "gamma"] + (["nu"] if dist == "t" else [])
    am = arch_model(np.zeros(10) + 1.0, mean="Zero", dist=ARCH_DIST[dist], **SPECS[model])
    return list(am.volatility.parameter_names()) + list(am.distribution.parameter_names())


def forecast(model: str, x: np.ndarray, params: np.ndarray, start: int, dist: str = "normal",
             sims: int = 1000, seed: int = 0, horizon: int = MAX_H) -> np.ndarray:
    """Variance forecasts 1..horizon days ahead made at the close of each day start..len(x)-1.

    GARCH, TARCH and NGARCH have closed-form multi-step forecasts. EGARCH and APARCH do not, so their forecasts are
    the average of `sims` simulated variance paths (Section 2.1 forecasts by "a daily volatility forecast path").
    """
    if model == "NGARCH":
        return ngarch_forecast(x, params, start, horizon)
    am = arch_model(x, mean="Zero", dist=ARCH_DIST[dist], **SPECS[model])
    fixed = am.fix(params)
    if model in ("GARCH", "TARCH"):
        f = fixed.forecast(horizon=horizon, start=start, reindex=False)
    else:
        f = fixed.forecast(horizon=horizon, start=start, reindex=False, method="simulation", simulations=sims,
                           random_state=np.random.RandomState(seed))
    return np.asarray(f.variance, float)


def persistence(model: str, params: dict) -> float:
    """alpha + gamma/2 + beta for TARCH, alpha + beta for GARCH and NGARCH (the rate at which forecasts mean-revert)."""
    if model == "TARCH":
        return params["alpha[1]"] + params["gamma[1]"] / 2 + params["beta[1]"]
    if model == "GARCH":
        return params["alpha[1]"] + params["beta[1]"]
    if model == "NGARCH":
        return params["alpha"] + params["beta"]
    return float("nan")
