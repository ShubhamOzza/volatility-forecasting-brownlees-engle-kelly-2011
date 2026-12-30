"""Forecast evaluation (Section 2.3): QL and MSE losses, window dating, Diebold-Mariano tests, panel averages."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm


def ql(proxy, h):
    """QL(s2, h) = s2/h - log(s2/h) - 1. Zero when s2 = h, and a function of the ratio only."""
    x = proxy / h
    return x - np.log(x) - 1


def mse(proxy, h):
    return (proxy - h) ** 2


LOSSES = {"QL": ql, "MSE": mse}


def loss_series(r: pd.Series, f: pd.DataFrame, h: int, start=None, end=None, dating: str = "origin",
                loss: str = "QL", drop_zero: bool = True) -> pd.Series:
    """The daily loss of the h-day forecasts whose target day lies in [start, end], indexed by target day.

    dating="origin": the forecast must also have been made inside the window, that is at the window's first
    trading day or the close just before it, or later. dating="target": every forecast with its target inside.
    Days with a zero return are dropped when drop_zero is set, because QL takes log(r^2).
    """
    pos = r.index.get_indexer(f.index)
    tpos = pos + h
    ok = (pos >= 0) & (tpos < len(r))
    pos, tpos = pos[ok], tpos[ok]
    fc = f[f"h{h}"].to_numpy()[ok]
    proxy = r.to_numpy()[tpos] ** 2
    tgt = r.index[tpos]
    sel = np.isfinite(fc)
    if drop_zero:
        sel &= proxy > 0
    if start is not None:
        sel &= tgt >= pd.Timestamp(start)
        if dating == "origin":
            sel &= pos >= r.index.searchsorted(pd.Timestamp(start)) - 1   # made at the close before the window or later
    if end is not None:
        sel &= tgt <= pd.Timestamp(end)
    return pd.Series(LOSSES[loss](proxy[sel], fc[sel]), index=tgt[sel])


def average(r, f, horizons, labels, start=None, end=None, dating="origin", loss="QL", drop_zero=True) -> pd.Series:
    return pd.Series({lab: loss_series(r, f, h, start, end, dating, loss, drop_zero).mean()
                      for h, lab in zip(horizons, labels)})


def dm_lag(h: int, n: int) -> int:
    """(h - 1) + floor(4 (n/100)^(2/9)): the overlap of h-day forecasts plus the usual Newey-West bandwidth."""
    return (h - 1) + int(math.floor(4 * (n / 100) ** (2 / 9)))


def diebold_mariano(d: pd.Series, h: int) -> dict:
    """One-sided test of H0: E[d] <= 0, where d = loss(reference) - loss(candidate) > 0 means the candidate is better.

    Bartlett-kernel (Newey-West) long-run variance. Returns the mean, t statistic, p-value and stars.
    """
    x = np.asarray(d.dropna(), float)
    n = len(x)
    m = x.mean()
    e = x - m
    lag = min(dm_lag(h, n), n - 1)
    lrv = e @ e / n
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    t = m / math.sqrt(lrv / n) if lrv > 0 else float("nan")
    p = float(1 - norm.cdf(t))
    return {"mean": float(m), "t": float(t), "p": p, "stars": stars(p), "n": n, "lag": lag}


def stars(p: float, levels=(0.10, 0.05, 0.01)) -> str:
    return "".join("*" for lv in levels if p < lv)


def pct_gain(base: float, alt: float) -> float:
    """Percentage gain of an alternative over the base (positive = lower loss), as in appendix Tables 1-5."""
    return 100 * (base - alt) / base


def perfect_forecast_floor_normal() -> float:
    """E[QL] of a perfect variance forecast with Gaussian returns: -E[log chi2_1] = -(digamma(1/2) + log 2)."""
    from scipy.special import digamma
    return float(-(digamma(0.5) + math.log(2)))


def perfect_forecast_floor_t(nu: float) -> float:
    """The same with unit-variance Student t returns: E[z^2] = 1, so E[QL] = -E[log z^2]."""
    from scipy.special import digamma
    return float(-(digamma(0.5) - digamma(nu / 2) + math.log(nu - 2)))
