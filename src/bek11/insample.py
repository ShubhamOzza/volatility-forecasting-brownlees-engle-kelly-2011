"""Section 4 (Tables 5 and 6): how unusual were the fall 2008 losses over 80 years of daily market returns?

TARCH is fitted once on all returns from July 1926 to December 2008. In-sample h-day forecasts use those
parameters: the forecast for day t made at the close of t-h starts from the one-step variance of day t-h+1 and
mean-reverts at rate rho = alpha + gamma/2 + beta for the remaining h-1 days.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from arch import arch_model
from numba import njit

from .losses import ql


def fit_tarch(r: pd.Series, dist: str):
    am = arch_model(r, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist=dist)
    return am.fit(disp="off", show_warning=False)


def insample_paths(r: pd.Series, params: pd.Series, h1: np.ndarray, horizons: list[int]) -> pd.DataFrame:
    """h-day in-sample variance forecasts by target day. h1[t] is the one-step variance of day t."""
    w, a, g, b = (params[k] for k in ("omega", "alpha[1]", "gamma[1]", "beta[1]"))
    rho = a + g / 2 + b
    out = {}
    for h in horizons:
        f = np.full(len(r), np.nan)
        cur = h1[:len(r) - h + 1].copy()
        for _ in range(h - 1):
            cur = w + rho * cur
        f[h - 1:] = cur
        out[f"h{h}"] = f
    return pd.DataFrame(out, index=r.index)


def daily_losses(r: pd.Series, paths: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    """QL of every in-sample forecast by target day; zero-return days are dropped."""
    proxy = r ** 2
    L = pd.DataFrame({lab: ql(proxy, paths[c]) for lab, c in zip(labels, paths.columns)}, index=r.index)
    return L[r != 0]


def table5(L: pd.DataFrame, windows: dict) -> pd.DataFrame:
    return pd.DataFrame({k: L.loc[a:b].mean() for k, (a, b) in windows.items()}).T


def historical_exceedance(L: pd.DataFrame, crisis: tuple[str, str]) -> tuple[pd.Series, pd.Series, int, pd.DataFrame]:
    """Share (%) of overlapping pre-crisis windows, as long as the crisis, whose mean loss is at least the crisis mean."""
    a, b = crisis
    crisis_loss = L.loc[a:b].mean()
    n = len(L.loc[a:b])
    before = L.loc[:pd.Timestamp(a) - pd.Timedelta(days=1)]
    roll = before.rolling(n).mean().dropna()
    return (roll >= crisis_loss).mean() * 100, crisis_loss, n, roll


@njit(cache=True)
def simulate_tarch(z, w, a, g, b):
    """Returns from TARCH driven by the unit-variance shocks z, started at the unconditional variance."""
    n = z.shape[0]
    r = np.empty(n)
    h = w / (1 - a - g / 2 - b)
    for t in range(n):
        r[t] = np.sqrt(h) * z[t]
        neg = 1.0 if r[t] < 0 else 0.0
        h = w + (a + g * neg) * r[t] ** 2 + b * h
    return r


def one_simulation(args) -> list[float]:
    """Simulate a TARCH-t history as long as the data, re-estimate TARCH-t on it, and return the mean in-sample
    losses of its last n_crisis days at each horizon (p.18-19)."""
    seed, n_obs, n_crisis, params, horizons = args
    w, a, g, b, nu = params
    rng = np.random.default_rng(seed)
    z = rng.standard_t(nu, n_obs) * np.sqrt((nu - 2) / nu)
    r = pd.Series(simulate_tarch(z, w, a, g, b))
    am = arch_model(r, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="t")
    res = am.fit(disp="off", show_warning=False, starting_values=np.array([w, a, g, b, nu]))
    paths = insample_paths(r, res.params, res.conditional_volatility.to_numpy() ** 2, horizons)
    tail = paths.iloc[-n_crisis:]
    rt = r.iloc[-n_crisis:].to_numpy() ** 2
    return [float(np.mean(ql(rt, tail[f"h{h}"].to_numpy()))) for h in horizons]
