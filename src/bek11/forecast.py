"""The real-time forecasting procedure of Section 2.1 (walk-forward), and the two baselines.

For a forecast window [start, end] the forecast origins are the close before `start` up to the close before `end`,
so every target day in the window has a one-day forecast. At each refit day the model is estimated on the returns
in its estimation window that end at that close, and those parameters make the forecasts at that close and at
every close until the next refit. No forecast uses a return from after its own origin.

Forecasts are stored by origin: row o, column "h5" is the variance forecast for the day five trading days after o.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import models
from .config import ROOT

CACHE = ROOT / "data" / "forecasts"


def origin_range(dates: pd.DatetimeIndex, start, end) -> tuple[int, int]:
    """Positions of the first and last forecast origin for target days in [start, end]."""
    first = int(dates.searchsorted(pd.Timestamp(start))) - 1
    last = int(dates.searchsorted(pd.Timestamp(end), side="right")) - 2
    if first < 0:
        raise ValueError("no data before the forecast window")
    return first, last


def refit_positions(dates: pd.DatetimeIndex, first: int, last: int, update: str) -> list[int]:
    """Positions of the refit closes: every day, or the last trading day of each week or month.
    The first origin is always a refit day so that it has parameters."""
    if update == "daily":
        return list(range(first, last + 1))
    per = dates[first:last + 1].to_period({"weekly": "W", "monthly": "M"}[update])
    is_last = np.append(per[1:] != per[:-1], True)
    pos = [first + int(i) for i in np.flatnonzero(is_last)]
    return pos if pos[0] == first else [first] + pos


def window_start(dates: pd.DatetimeIndex, d: int, window) -> int:
    if window == "expanding":
        return 0
    return int(dates.searchsorted(dates[d] - pd.DateOffset(years=int(window)), side="right"))


def walk_forward(r: pd.Series, model: str, strategy: dict, start, end, horizons: list[int],
                 sims: int = 1000, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Out-of-sample variance forecasts of one model under one estimation strategy.

    Returns (forecasts by origin, parameter estimates by refit day).
    """
    x, dates = r.to_numpy(float), r.index
    first, last = origin_range(dates, start, end)
    refits = refit_positions(dates, first, last, strategy["update"])
    cols = [h - 1 for h in horizons]
    out = np.full((last - first + 1, len(horizons)), np.nan)
    rows, prev = [], None
    for j, d in enumerate(refits):
        nxt = refits[j + 1] if j + 1 < len(refits) else last + 1
        ws = window_start(dates, d, strategy["window"])
        try:
            params = models.fit(model, x[ws:d + 1], strategy["dist"], prev)
            if not np.all(np.isfinite(params)):
                raise ValueError("non-finite estimate")
        except Exception:                      # keep last week's parameters if an optimisation fails outright
            if prev is None:
                raise
            params = prev
        prev = params
        v = models.forecast(model, x[ws:nxt], params, d - ws, strategy["dist"], sims, seed + j)
        out[d - first:nxt - first] = v[:, cols]
        rows.append(params)
    f = pd.DataFrame(out, index=dates[first:last + 1], columns=[f"h{h}" for h in horizons])
    f.index.name = "origin"
    p = pd.DataFrame(rows, index=dates[refits], columns=models.param_names(model, strategy["dist"]))
    p.index.name = "refit"
    return f, p


def his(r: pd.Series, days: int, start, end, horizons: list[int]) -> pd.DataFrame:
    """60-day historical variance: the mean squared return of the last `days` days, the same for every horizon."""
    first, last = origin_range(r.index, start, end)
    m = (r ** 2).rolling(days).mean().iloc[first:last + 1].to_numpy()
    f = pd.DataFrame(np.repeat(m[:, None], len(horizons), axis=1), index=r.index[first:last + 1],
                     columns=[f"h{h}" for h in horizons])
    f.index.name = "origin"
    return f


def ewma(r: pd.Series, lam: float, init_days: int, start, end, horizons: list[int]) -> pd.DataFrame:
    """RiskMetrics: h(t+1) = lam h(t) + (1 - lam) r(t)^2, started at the mean square of the first init_days returns."""
    x = r.to_numpy(float)
    h = np.empty(len(x) + 1)
    h[0] = np.mean(x[:init_days] ** 2)
    for t in range(len(x)):
        h[t + 1] = lam * h[t] + (1 - lam) * x[t] ** 2
    first, last = origin_range(r.index, start, end)
    m = h[first + 1:last + 2]
    f = pd.DataFrame(np.repeat(m[:, None], len(horizons), axis=1), index=r.index[first:last + 1],
                     columns=[f"h{h_}" for h_ in horizons])
    f.index.name = "origin"
    return f


def cache_paths(name: str):
    CACHE.mkdir(parents=True, exist_ok=True)
    return CACHE / f"{name}.parquet", CACHE / f"{name}_params.parquet"


def load_or_run(name: str, r: pd.Series, model: str, strategy: dict, start, end, horizons, sims=1000, seed=0,
                refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read cached forecasts if they exist, otherwise run walk_forward and cache them."""
    fp, pp = cache_paths(name)
    if fp.exists() and pp.exists() and not refresh:
        return pd.read_parquet(fp), pd.read_parquet(pp)
    f, p = walk_forward(r, model, strategy, start, end, horizons, sims, seed)
    f.to_parquet(fp)
    p.to_parquet(pp)
    return f, p
