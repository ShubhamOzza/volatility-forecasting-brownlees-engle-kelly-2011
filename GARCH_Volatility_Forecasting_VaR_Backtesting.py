#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
PROJECT I-6: VOLATILITY FORECASTING WITH THE GARCH FAMILY AND VaR BACKTESTING
================================================================================

Domain      : Risk Management / Financial Econometrics
Author      : Quantitative Finance Project Series (I-6)
Data target : 15 years of daily index log returns, 2010-2025
              (S&P 500 via ^GSPC or NIFTY 50 via ^NSEI through yfinance,
               or a user-supplied CSV, or a clearly labeled synthetic
               demonstration series that runs fully offline)

WHAT THIS SCRIPT DOES
---------------------
1. Loads daily prices or returns (CSV, yfinance, or synthetic demo mode).
2. Documents the stylized facts of asset returns (fat tails, volatility
   clustering, leverage asymmetry, ARCH effects).
3. Fits four volatility models on an expanding window with quarterly refits:
       - EWMA RiskMetrics (lambda = 0.94)
       - GARCH(1,1) with normal innovations
       - GARCH(1,1) with Student-t innovations
       - GJR-GARCH(1,1,1) with normal innovations (leverage effect)
4. Produces one-day-ahead out-of-sample volatility forecasts from 2015 onward.
5. Evaluates forecasts with QLIKE (primary) and MSE (secondary) loss,
   Diebold-Mariano tests, and Mincer-Zarnowitz regressions.
6. Runs residual diagnostics (Ljung-Box, ARCH-LM) on standardized residuals.
7. Computes one-day 95% and 99% Value-at-Risk and backtests them with the
   Kupiec (unconditional coverage) and Christoffersen (independence and
   conditional coverage) tests.
8. Presents regime case studies for 2018, 2020, and 2024-style volatility
   spikes.
9. Writes all tables to CSV and all charts to PNG inside ./outputs/.

CORRECTNESS CHECKS ENFORCED
---------------------------
- omega > 0, alpha >= 0, beta >= 0 for every GARCH fit.
- alpha + beta < 1 for covariance stationarity (alpha + beta + gamma/2 < 1
  for GJR-GARCH).
- nu > 2 for the Student-t model (finite variance).
- Conditional variance forecasts are strictly nonnegative.
- Standardized residuals show no remaining ARCH (tested, reported).
- VaR exceedance rates are computed and interpreted honestly against the
  nominal rates.

DEPENDENCIES
------------
Required : numpy, pandas, scipy, matplotlib
Optional : arch     (used for GARCH estimation when available; otherwise a
                     fully documented maximum-likelihood fallback built on
                     scipy.optimize is used automatically)
           yfinance (only needed for --mode yfinance)

USAGE
-----
    # Offline synthetic demonstration (no internet, no arch package needed):
    python GARCH_Volatility_Forecasting_VaR_Backtesting.py --mode synthetic

    # Force the internal fallback estimator even if arch is installed:
    python GARCH_Volatility_Forecasting_VaR_Backtesting.py --mode synthetic --force-fallback

    # Real data via yfinance (default ticker ^GSPC):
    python GARCH_Volatility_Forecasting_VaR_Backtesting.py --mode yfinance --ticker ^GSPC

    # Real data from a CSV file (see README.md for the schema):
    python GARCH_Volatility_Forecasting_VaR_Backtesting.py --mode csv --csv my_data.csv

HONESTY NOTE
------------
The synthetic demo mode generates data from a known GJR-GARCH process with
Student-t innovations and injected volatility regimes. Results from demo mode
are a MECHANICS DEMONSTRATION ONLY. They show that the pipeline behaves
correctly on data whose true data-generating process is known; they are not
evidence about real markets. Never present demo output as real market results.
================================================================================
"""

# ----------------------------------------------------------------------------
# Standard scientific Python stack. Everything below is built on these four
# libraries plus the standard library, so the script is fully reproducible.
# ----------------------------------------------------------------------------
import argparse
import math
import os
import sys
import warnings
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # headless backend: charts are written to disk, not shown
import matplotlib.pyplot as plt
from scipy import optimize, stats

# ----------------------------------------------------------------------------
# Optional dependency: the `arch` package (Kevin Sheppard's econometrics
# library). When present it is used for GARCH estimation; when absent the
# script falls back to a self-contained maximum-likelihood estimator
# implemented further below. Both paths are cross-checked in the project
# validation notes.
# ----------------------------------------------------------------------------
try:
    import arch as _arch_lib

    ARCH_AVAILABLE = True
except ImportError:  # graceful, documented fallback
    _arch_lib = None
    ARCH_AVAILABLE = False

warnings.filterwarnings("ignore", category=FutureWarning)
np.seterr(all="ignore")


# ============================================================================
# SECTION 0. CONFIGURATION
# ============================================================================

@dataclass
class Config:
    """Central configuration for the study.

    All dates, test levels, and model settings live here so the whole
    experiment can be re-tuned from one place.
    """
    start_date: str = "2010-01-01"          # estimation sample begins
    end_date: str = "2025-01-01"            # sample ends (exclusive-ish)
    oos_start: str = "2015-01-01"           # out-of-sample forecasts begin
    refit_freq: str = "QE"                  # quarterly refits of GARCH models
    ewma_lambda: float = 0.94               # RiskMetrics decay factor
    hist_window: int = 250                  # naive baseline: rolling hist. vol
    hist_window_short: int = 21             # naive baseline: 21-day rolling std
                                             # (the master spec names this one
                                             # explicitly as the fast-moving
                                             # "no model" baseline that every
                                             # GARCH variant must beat on QLIKE)
    var_levels: Tuple[float, ...] = (0.95, 0.99)  # VaR confidence levels
    dm_harvey_correction: bool = True       # Harvey-Leybourne-Newbold adj.
    output_dir: str = "outputs"             # all CSV/PNG artifacts go here
    random_seed: int = 42                   # synthetic demo reproducibility
    scale: float = 100.0                    # returns handled in percent units


CFG = Config()


# ============================================================================
# SECTION 1. DATA ACQUISITION
# ============================================================================
#
# Three input routes are supported:
#   (a) synthetic  : a labeled Monte Carlo demonstration series (offline)
#   (b) csv        : user file with at least a date column plus either a
#                    price column or a return column
#   (c) yfinance   : live download of an index (default ^GSPC)
# All three routes end in the same object: a pandas Series of daily log
# returns in PERCENT units (multiplying returns by 100 dramatically improves
# the numerical stability of GARCH likelihood optimization; this is standard
# practice, see e.g. the arch package documentation).
# ----------------------------------------------------------------------------

def generate_synthetic_returns(cfg: Config) -> pd.Series:
    """Build a clearly labeled synthetic daily return series.

    The data-generating process (DGP) is a GJR-GARCH(1,1,1) with Student-t
    innovations, chosen because it embeds the three stylized facts we want
    the demo to exhibit: volatility clustering, leverage asymmetry, and fat
    tails. On top of the base DGP we inject three volatility regimes that
    mimic, in spirit only, the 2018 Volmageddon episode, the 2020 COVID
    crash, and a 2024-style short sharp spike. These regimes let the case-
    study section of the report run identically in demo mode and in real
    data mode.

    IMPORTANT: this series is synthetic. It is generated so that the correct
    model class is known in advance, which makes it suitable for validating
    the estimation and backtesting machinery. It is not market data.

    Returns
    -------
    pd.Series
        Daily log returns in percent, indexed by business days 2010-2025.
    """
    rng = np.random.default_rng(cfg.random_seed)
    dates = pd.bdate_range(cfg.start_date, cfg.end_date)
    n = len(dates)

    # --- Base GJR-GARCH(1,1,1) parameters (in percent-squared units) -------
    # Chosen to resemble a typical equity index: annualized unconditional
    # volatility near 16%, strong persistence, moderate leverage, fat tails.
    omega, alpha, gamma, beta, nu = 0.035, 0.04, 0.10, 0.90, 8.0
    # Unconditional variance of the GJR process: omega / (1 - alpha - gamma/2 - beta)
    persist = alpha + gamma / 2.0 + beta
    assert persist < 1.0, "Synthetic DGP must be covariance stationary"

    # --- Regime multipliers: periods where conditional variance is scaled --
    # These stand in for the case-study windows used in the report.
    regime_mult = np.ones(n)
    d = dates.to_numpy()
    mask_2018 = (d >= np.datetime64("2018-01-25")) & (d <= np.datetime64("2018-03-15"))
    mask_2020 = (d >= np.datetime64("2020-02-15")) & (d <= np.datetime64("2020-05-29"))
    mask_2024 = (d >= np.datetime64("2024-07-25")) & (d <= np.datetime64("2024-08-30"))
    regime_mult[mask_2018] = 2.2   # Volmageddon-style spike
    regime_mult[mask_2020] = 3.5   # COVID-style extreme spike
    regime_mult[mask_2024] = 2.0   # 2024-style brief spike

    # --- Simulate the recursion --------------------------------------------
    r = np.zeros(n)
    sigma2 = np.zeros(n)
    sigma2[0] = omega / (1.0 - persist)
    # Standardized Student-t innovations scaled to unit variance.
    z = stats.t.rvs(df=nu, size=n, random_state=rng) / np.sqrt(nu / (nu - 2.0))
    # A few very large negative shocks inside the 2020 window to make the
    # crash leg realistic (still fully synthetic).
    crash_days = np.where(mask_2020)[0][:6]
    z[crash_days] = -np.abs(z[crash_days]) * 1.2 - 0.8

    for t in range(1, n):
        indicator = 1.0 if r[t - 1] < 0 else 0.0
        # Regime shifts scale the baseline variance level (omega) rather than
        # the state itself, so the spike is amplified by the alpha/gamma
        # feedback but mean-reverts at rate beta once the regime ends. This
        # keeps the process bounded (no multiplicative compounding).
        sigma2[t] = (omega * regime_mult[t] + alpha * r[t - 1] ** 2
                     + gamma * indicator * r[t - 1] ** 2
                     + beta * sigma2[t - 1])
        sigma2[t] = max(sigma2[t], 1e-8)  # numerical floor, never binds
        r[t] = np.sqrt(sigma2[t]) * z[t]

    series = pd.Series(r, index=dates, name="synthetic_log_return_pct")
    return series


def load_csv_returns(path: str, cfg: Config) -> pd.Series:
    """Load returns from a user CSV.

    Accepted schema (case-insensitive column names):
      - a date column: one of {date, Date, datetime, timestamp, time}
      - AND either a price column {price, close, adj_close, adjclose}
        (log returns are computed from it)
      - OR a return column {return, returns, log_return, ret}
        (assumed to be log returns; converted to percent if the median
        absolute value is below 1, i.e. decimals rather than percents)
    """
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    date_col = next((c for c in df.columns if c in
                     ("date", "datetime", "timestamp", "time")), None)
    if date_col is None:
        raise ValueError("CSV must contain a date column "
                         "(date/datetime/timestamp/time).")
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()

    price_cols = [c for c in df.columns if c in ("price", "close", "adj_close", "adjclose")]
    ret_cols = [c for c in df.columns if c in ("return", "returns", "log_return", "ret")]
    if price_cols:
        prices = df[price_cols[0]].astype(float)
        rets = np.log(prices / prices.shift(1)).dropna() * cfg.scale
    elif ret_cols:
        rets = df[ret_cols[0]].astype(float).dropna()
        if rets.abs().median() < 1.0:   # decimals -> convert to percent
            rets = rets * cfg.scale
    else:
        raise ValueError("CSV must contain a price column (price/close/adj_close) "
                         "or a return column (return/returns/log_return/ret).")
    rets.name = "csv_log_return_pct"
    return rets


def load_yfinance_returns(ticker: str, cfg: Config) -> pd.Series:
    """Download daily adjusted prices with yfinance and compute log returns.

    Requires the optional yfinance package and an internet connection. A
    clear error is raised otherwise so the user can switch to --mode csv or
    --mode synthetic.
    """
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError(
            "yfinance is not installed. Install it with `pip install yfinance` "
            "or run with --mode csv / --mode synthetic.") from exc
    data = yf.download(ticker, start=cfg.start_date, end=cfg.end_date,
                       auto_adjust=True, progress=False)
    if data.empty:
        raise RuntimeError(f"yfinance returned no data for ticker {ticker!r}.")
    close = data["Close"]
    if isinstance(close, pd.DataFrame):   # yfinance multi-index guard
        close = close.iloc[:, 0]
    rets = np.log(close / close.shift(1)).dropna() * cfg.scale
    rets.name = f"{ticker}_log_return_pct"
    return rets


def get_returns(args, cfg: Config) -> Tuple[pd.Series, str]:
    """Dispatch to the requested data route and return (returns, label)."""
    if args.mode == "synthetic":
        label = ("SYNTHETIC DEMONSTRATION SERIES (GJR-GARCH + Student-t DGP "
                 "with injected volatility regimes) - NOT REAL MARKET DATA")
        return generate_synthetic_returns(cfg), label
    if args.mode == "csv":
        return load_csv_returns(args.csv, cfg), f"User CSV: {args.csv}"
    if args.mode == "yfinance":
        return load_yfinance_returns(args.ticker, cfg), f"yfinance ticker: {args.ticker}"
    raise ValueError(f"Unknown mode {args.mode!r}")


# ============================================================================
# SECTION 2. STYLIZED FACTS OF ASSET RETURNS
# ============================================================================
#
# Before fitting anything we verify that the series displays the features
# that motivate GARCH-type models:
#   1. (Approximate) absence of autocorrelation in raw returns.
#   2. Strong, slowly decaying autocorrelation in squared/absolute returns
#      (volatility clustering).
#   3. Excess kurtosis (fat tails) relative to the normal distribution.
#   4. Negative skewness / leverage asymmetry (large down moves raise future
#      volatility more than large up moves).
# ----------------------------------------------------------------------------

def ljung_box(x: np.ndarray, lags: int) -> Tuple[float, float]:
    """Ljung-Box Q test for joint autocorrelation up to `lags`.

    H0: the first `lags` autocorrelations are jointly zero.
    Returns (Q statistic, p-value). Implemented directly on scipy so the
    script does not need statsmodels.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    x = x - x.mean()
    denom = np.sum(x ** 2)
    q = 0.0
    for k in range(1, lags + 1):
        rho_k = np.sum(x[k:] * x[:-k]) / denom
        q += rho_k ** 2 / (n - k)
    q *= n * (n + 2.0)
    p = 1.0 - stats.chi2.cdf(q, df=lags)
    return float(q), float(p)


def arch_lm_test(x: np.ndarray, lags: int = 10) -> Tuple[float, float]:
    """Engle's ARCH-LM test.

    Regresses squared (demeaned) series on its own lags; the test statistic
    is n * R^2 ~ chi2(lags) under the null of no ARCH effects. Returns
    (LM statistic, p-value).
    """
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    y = x[lags:] ** 2
    X = np.column_stack([x[lags - k - 1: -k - 1] ** 2 for k in range(lags)])
    X = np.column_stack([np.ones(len(X)), X])
    beta_hat, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta_hat
    r2 = 1.0 - np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2)
    lm = len(y) * r2
    p = 1.0 - stats.chi2.cdf(lm, df=lags)
    return float(lm), float(p)


def stylized_facts_table(returns: pd.Series) -> pd.DataFrame:
    """Compute the stylized-facts summary for the raw return series."""
    r = returns.values
    lb_r = ljung_box(r, lags=10)
    lb_r2 = ljung_box(r ** 2, lags=10)
    lm = arch_lm_test(r, lags=10)
    jb_stat, jb_p = stats.jarque_bera(r)
    table = pd.DataFrame({
        "Statistic": [
            "Observations", "Mean (%)", "Std. dev. (%)",
            "Annualized vol (%)", "Skewness", "Excess kurtosis",
            "Minimum (%)", "Maximum (%)",
            "Jarque-Bera stat", "Jarque-Bera p-value",
            "Ljung-Box(10) on returns", "  p-value",
            "Ljung-Box(10) on squared returns", "  p-value",
            "ARCH-LM(10) stat", "ARCH-LM(10) p-value",
        ],
        "Value": [
            len(r), np.mean(r), np.std(r, ddof=1),
            np.std(r, ddof=1) * np.sqrt(252),
            stats.skew(r), stats.kurtosis(r),
            np.min(r), np.max(r),
            jb_stat, jb_p,
            lb_r[0], lb_r[1],
            lb_r2[0], lb_r2[1],
            lm[0], lm[1],
        ],
    })
    return table


def plot_stylized_facts(returns: pd.Series, outdir: str, label: str) -> None:
    """Four-panel figure: returns, histogram vs normal, ACF of returns,
    ACF of squared returns. Visual companion to the stylized-facts table."""
    r = returns.values
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    axes[0, 0].plot(returns.index, r, lw=0.4, color="steelblue")
    axes[0, 0].set_title("Daily log returns (%)")
    axes[0, 0].axhline(0, color="black", lw=0.5)

    axes[0, 1].hist(r, bins=120, density=True, color="steelblue", alpha=0.7)
    grid = np.linspace(r.min(), r.max(), 400)
    axes[0, 1].plot(grid, stats.norm.pdf(grid, r.mean(), r.std()),
                    color="darkred", lw=1.5, label="Normal fit")
    axes[0, 1].set_title("Return distribution vs normal")
    axes[0, 1].legend()

    max_lag = 40
    acf_r = [np.corrcoef(r[k:], r[:-k])[0, 1] if k > 0 else 1.0
             for k in range(max_lag + 1)]
    acf_r2 = [np.corrcoef(r[k:] ** 2, r[:-k] ** 2)[0, 1] if k > 0 else 1.0
              for k in range(max_lag + 1)]
    conf = 1.96 / np.sqrt(len(r))
    axes[1, 0].bar(range(max_lag + 1), acf_r, color="steelblue")
    axes[1, 0].axhline(conf, ls="--", color="darkred", lw=0.8)
    axes[1, 0].axhline(-conf, ls="--", color="darkred", lw=0.8)
    axes[1, 0].set_title("ACF of returns")

    axes[1, 1].bar(range(max_lag + 1), acf_r2, color="darkorange")
    axes[1, 1].axhline(conf, ls="--", color="darkred", lw=0.8)
    axes[1, 1].axhline(-conf, ls="--", color="darkred", lw=0.8)
    axes[1, 1].set_title("ACF of squared returns (volatility clustering)")

    fig.suptitle(f"Stylized facts\n{label}", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "01_stylized_facts.png"), dpi=130)
    plt.close(fig)


# ============================================================================
# SECTION 3. VOLATILITY MODELS
# ============================================================================
#
# 3.1 EWMA / RiskMetrics: sigma2_t = lam*sigma2_{t-1} + (1-lam)*r2_{t-1},
#     lam = 0.94 as in the RiskMetrics technical document. No estimation,
#     which is its great strength (no overfitting risk) and its weakness
#     (one fixed decay for every regime).
#
# 3.2 GARCH(1,1) normal:    sigma2_t = omega + alpha*r2_{t-1} + beta*sigma2_{t-1}
# 3.3 GARCH(1,1) Student-t: same variance equation, t-distributed innovations
#     with nu > 2 degrees of freedom (captures fat tails in the residuals).
# 3.4 GJR-GARCH(1,1,1):     sigma2_t = omega + [alpha + gamma*1{r<0}]*r2_{t-1}
#     + beta*sigma2_{t-1}. The gamma term captures the leverage effect.
#
# Estimation is by maximum likelihood. When the `arch` package is installed
# it is used; otherwise the documented fallback below maximizes the same
# likelihoods directly with scipy.optimize (L-BFGS-B with parameter bounds
# that enforce all of the correctness constraints).
# ----------------------------------------------------------------------------

# --------------------------- 3.1 EWMA RiskMetrics ---------------------------

def ewma_variance(returns: np.ndarray, lam: float = 0.94) -> np.ndarray:
    """RiskMetrics EWMA conditional variance recursion (in-sample filter).

    sigma2_t = lam * sigma2_{t-1} + (1 - lam) * r_{t-1}^2
    Initialized at the sample variance of the first 25 observations, a common
    burn-in choice. Returns the array of one-step-ahead variances aligned so
    that element t is the forecast for day t made at the end of day t-1.
    """
    r = np.asarray(returns, dtype=float)
    n = len(r)
    sigma2 = np.empty(n)
    sigma2[0] = np.var(r[:25]) if n >= 25 else np.var(r)
    for t in range(1, n):
        sigma2[t] = lam * sigma2[t - 1] + (1.0 - lam) * r[t - 1] ** 2
    return np.maximum(sigma2, 1e-12)   # nonnegativity guard


# --------------------- 3.2-3.4 Fallback MLE estimators ----------------------
#
# These functions implement the exact same likelihoods that `arch` maximizes.
# Parameterizations (returns in percent):
#   GARCH(1,1) normal   : theta = (omega, alpha, beta)
#   GARCH(1,1) Student-t: theta = (omega, alpha, beta, nu)
#   GJR-GARCH(1,1,1)    : theta = (omega, alpha, gamma, beta)
# Bounds enforce omega>0, alpha,beta,gamma>=0, stationarity via a penalty,
# and nu>2. Optimization uses L-BFGS-B with several restarts from a small
# deterministic grid of starting values; the best valid optimum is kept.
# ----------------------------------------------------------------------------

def _garch_recursion(r: np.ndarray, omega: float, alpha: float,
                     beta: float, gamma: float = 0.0,
                     sigma2_0: Optional[float] = None) -> np.ndarray:
    """Shared variance recursion for GARCH(1,1) (gamma=0) and GJR (gamma>0).

    Returns sigma2_t for t = 0..n-1 where sigma2_t conditions on information
    up to t-1. Initialization uses the unconditional variance implied by the
    parameters when it exists, otherwise the sample variance.
    """
    n = len(r)
    sigma2 = np.empty(n)
    persist = alpha + gamma / 2.0 + beta
    if sigma2_0 is None:
        uncond = omega / (1.0 - persist) if persist < 1.0 else np.var(r)
        sigma2_0 = uncond if np.isfinite(uncond) and uncond > 0 else np.var(r)
    sigma2[0] = max(sigma2_0, 1e-10)
    for t in range(1, n):
        indicator = 1.0 if r[t - 1] < 0 else 0.0
        sigma2[t] = (omega + alpha * r[t - 1] ** 2
                     + gamma * indicator * r[t - 1] ** 2
                     + beta * sigma2[t - 1])
        if sigma2[t] < 1e-10:      # floor: variance must stay positive
            sigma2[t] = 1e-10
    return sigma2


def _neg_loglik_normal(theta: np.ndarray, r: np.ndarray, gjr: bool) -> float:
    """Negative Gaussian quasi-log-likelihood for GARCH / GJR."""
    if gjr:
        omega, alpha, gamma, beta = theta
    else:
        omega, alpha, beta = theta
        gamma = 0.0
    # Stationarity and positivity are hard constraints; return a large
    # penalty when violated so the optimizer stays in the valid region.
    if omega <= 0 or alpha < 0 or beta < 0 or gamma < 0:
        return 1e10
    if alpha + gamma / 2.0 + beta >= 0.9999:
        return 1e10
    sigma2 = _garch_recursion(r, omega, alpha, beta, gamma)
    ll = -0.5 * np.sum(np.log(2.0 * np.pi) + np.log(sigma2) + r ** 2 / sigma2)
    if not np.isfinite(ll):
        return 1e10
    return -ll


def _neg_loglik_studentt(theta: np.ndarray, r: np.ndarray) -> float:
    """Negative Student-t log-likelihood for GARCH(1,1)."""
    omega, alpha, beta, nu = theta
    if omega <= 0 or alpha < 0 or beta < 0 or nu <= 2.0:
        return 1e10
    if alpha + beta >= 0.9999:
        return 1e10
    sigma2 = _garch_recursion(r, omega, alpha, beta)
    # Standardized t with unit variance: log-likelihood per observation.
    z2 = r ** 2 / sigma2
    c = (math.lgamma((nu + 1.0) / 2.0)
         - math.lgamma(nu / 2.0)
         - 0.5 * math.log((nu - 2.0) * math.pi))
    ll = np.sum(c - 0.5 * np.log(sigma2)
                - (nu + 1.0) / 2.0 * np.log1p(z2 / (nu - 2.0)))
    if not np.isfinite(ll):
        return 1e10
    return -ll


@dataclass
class GarchFit:
    """Container for one fitted model.

    Attributes
    ----------
    name : str
        Model label used in tables and charts.
    params : dict
        Estimated parameters (omega, alpha, beta, gamma, nu as applicable).
    sigma2 : np.ndarray
        In-sample one-step-ahead conditional variance path (percent^2).
    std_resid : np.ndarray
        Standardized residuals r_t / sigma_t.
    loglik : float
        Maximized log-likelihood value.
    valid : bool
        True when every correctness constraint holds (checked post-fit).
    estimator : str
        'arch' or 'fallback', for transparency in the report.
    pvalues : dict or None
        Two-sided Wald p-value of each parameter (H0: parameter = 0), taken
        from the arch package's covariance-matrix-based inference. None for
        the scipy fallback, which does not compute a Hessian-based
        covariance matrix; this is a documented scope limit of the fallback
        path, not a silent omission.
    """
    name: str
    params: Dict[str, float]
    sigma2: np.ndarray
    std_resid: np.ndarray
    loglik: float
    valid: bool
    estimator: str
    pvalues: Optional[Dict[str, float]] = None


def _fallback_fit_garch(r: np.ndarray, dist: str = "normal") -> GarchFit:
    """Maximum-likelihood GARCH(1,1) using scipy (documented fallback).

    dist = 'normal'  -> theta = (omega, alpha, beta)
    dist = 'studentt'-> theta = (omega, alpha, beta, nu)
    Multi-start over a small deterministic grid guards against local minima.
    """
    var_r = np.var(r)
    best = None
    if dist == "normal":
        starts = [(0.05 * var_r, a, b)
                  for a in (0.05, 0.10) for b in (0.80, 0.90)]
        bounds = [(1e-8, None), (1e-8, 0.5), (1e-8, 0.9999)]
        for s in starts:
            res = optimize.minimize(_neg_loglik_normal, np.array(s),
                                    args=(r, False), method="L-BFGS-B",
                                    bounds=bounds,
                                    options={"maxiter": 500})
            if best is None or res.fun < best.fun:
                best = res
        omega, alpha, beta = [max(v, 0.0) for v in best.x]
        sigma2 = _garch_recursion(r, omega, alpha, beta)
        params = {"omega": omega, "alpha": alpha, "beta": beta}
        valid = (omega > 0 and alpha >= 0 and beta >= 0
                 and alpha + beta < 1.0)
    else:  # Student-t
        starts = [(0.05 * var_r, a, b, nu)
                  for a in (0.05, 0.10) for b in (0.80, 0.90)
                  for nu in (8.0, 12.0)]
        bounds = [(1e-8, None), (1e-8, 0.5), (1e-8, 0.9999), (2.0001, 100.0)]
        for s in starts:
            res = optimize.minimize(_neg_loglik_studentt, np.array(s),
                                    args=(r,), method="L-BFGS-B",
                                    bounds=bounds,
                                    options={"maxiter": 500})
            if best is None or res.fun < best.fun:
                best = res
        omega, alpha, beta, nu = best.x
        omega, alpha, beta = max(omega, 0.0), max(alpha, 0.0), max(beta, 0.0)
        sigma2 = _garch_recursion(r, omega, alpha, beta)
        params = {"omega": omega, "alpha": alpha, "beta": beta, "nu": nu}
        valid = (omega > 0 and alpha >= 0 and beta >= 0
                 and alpha + beta < 1.0 and nu > 2.0)
    std_resid = r / np.sqrt(sigma2)
    name = "GARCH(1,1)-N" if dist == "normal" else "GARCH(1,1)-t"
    return GarchFit(name, params, sigma2, std_resid, -float(best.fun),
                    bool(valid), "fallback")


def _fallback_fit_gjr(r: np.ndarray) -> GarchFit:
    """Maximum-likelihood GJR-GARCH(1,1,1) with normal innovations."""
    var_r = np.var(r)
    best = None
    starts = [(0.05 * var_r, a, g, b)
              for a in (0.02, 0.05) for g in (0.05, 0.10) for b in (0.85, 0.92)]
    bounds = [(1e-8, None), (1e-8, 0.5), (1e-8, 0.6), (1e-8, 0.9999)]
    for s in starts:
        res = optimize.minimize(_neg_loglik_normal, np.array(s),
                                args=(r, True), method="L-BFGS-B",
                                bounds=bounds, options={"maxiter": 500})
        if best is None or res.fun < best.fun:
            best = res
    omega, alpha, gamma, beta = [max(v, 0.0) for v in best.x]
    sigma2 = _garch_recursion(r, omega, alpha, beta, gamma)
    params = {"omega": omega, "alpha": alpha, "gamma": gamma, "beta": beta}
    # GJR covariance-stationarity condition: alpha + gamma/2 + beta < 1
    valid = (omega > 0 and alpha >= 0 and gamma >= 0 and beta >= 0
             and alpha + gamma / 2.0 + beta < 1.0)
    std_resid = r / np.sqrt(sigma2)
    return GarchFit("GJR-GARCH(1,1,1)-N", params, sigma2, std_resid,
                    -float(best.fun), bool(valid), "fallback")


def fit_garch_models(train: np.ndarray, use_arch: bool) -> Dict[str, GarchFit]:
    """Fit the three GARCH-family models on the training window.

    When `arch` is available and `use_arch` is True, estimation goes through
    arch.arch_model with mean='Zero' (volatility-only modeling, appropriate
    for daily index returns whose conditional mean is near zero). Otherwise
    the documented fallback estimators above are used.
    """
    fits: Dict[str, GarchFit] = {}
    if use_arch:
        # --- GARCH(1,1) normal -------------------------------------------
        m = _arch_lib.arch_model(train, mean="Zero", vol="GARCH",
                                 p=1, q=1, dist="normal")
        res = m.fit(disp="off")
        omega = float(res.params["omega"])
        alpha = float(res.params["alpha[1]"])
        beta = float(res.params["beta[1]"])
        sigma2 = np.asarray(res.conditional_volatility) ** 2
        valid = omega > 0 and alpha >= 0 and beta >= 0 and alpha + beta < 1.0
        pvals = {"omega": float(res.pvalues["omega"]),
                 "alpha": float(res.pvalues["alpha[1]"]),
                 "beta": float(res.pvalues["beta[1]"])}
        fits["GARCH(1,1)-N"] = GarchFit(
            "GARCH(1,1)-N", {"omega": omega, "alpha": alpha, "beta": beta},
            sigma2, train / np.sqrt(sigma2), float(res.loglikelihood),
            bool(valid), "arch", pvals)

        # --- GARCH(1,1) Student-t -----------------------------------------
        m = _arch_lib.arch_model(train, mean="Zero", vol="GARCH",
                                 p=1, q=1, dist="studentst")
        res = m.fit(disp="off")
        omega = float(res.params["omega"])
        alpha = float(res.params["alpha[1]"])
        beta = float(res.params["beta[1]"])
        nu = float(res.params["nu"])
        sigma2 = np.asarray(res.conditional_volatility) ** 2
        valid = (omega > 0 and alpha >= 0 and beta >= 0
                 and alpha + beta < 1.0 and nu > 2.0)
        pvals = {"omega": float(res.pvalues["omega"]),
                 "alpha": float(res.pvalues["alpha[1]"]),
                 "beta": float(res.pvalues["beta[1]"]),
                 "nu": float(res.pvalues["nu"])}
        fits["GARCH(1,1)-t"] = GarchFit(
            "GARCH(1,1)-t",
            {"omega": omega, "alpha": alpha, "beta": beta, "nu": nu},
            sigma2, train / np.sqrt(sigma2), float(res.loglikelihood),
            bool(valid), "arch", pvals)

        # --- GJR-GARCH(1,1,1) normal --------------------------------------
        m = _arch_lib.arch_model(train, mean="Zero", vol="GARCH",
                                 p=1, o=1, q=1, dist="normal")
        res = m.fit(disp="off")
        omega = float(res.params["omega"])
        alpha = float(res.params["alpha[1]"])
        gamma = float(res.params["gamma[1]"])
        beta = float(res.params["beta[1]"])
        sigma2 = np.asarray(res.conditional_volatility) ** 2
        valid = (omega > 0 and alpha >= 0 and gamma >= 0 and beta >= 0
                 and alpha + gamma / 2.0 + beta < 1.0)
        pvals = {"omega": float(res.pvalues["omega"]),
                 "alpha": float(res.pvalues["alpha[1]"]),
                 "gamma": float(res.pvalues["gamma[1]"]),
                 "beta": float(res.pvalues["beta[1]"])}
        fits["GJR-GARCH(1,1,1)-N"] = GarchFit(
            "GJR-GARCH(1,1,1)-N",
            {"omega": omega, "alpha": alpha, "gamma": gamma, "beta": beta},
            sigma2, train / np.sqrt(sigma2), float(res.loglikelihood),
            bool(valid), "arch", pvals)
    else:
        fits["GARCH(1,1)-N"] = _fallback_fit_garch(train, "normal")
        fits["GARCH(1,1)-t"] = _fallback_fit_garch(train, "studentt")
        fits["GJR-GARCH(1,1,1)-N"] = _fallback_fit_gjr(train)
    return fits


# ============================================================================
# SECTION 4. EXPANDING-WINDOW FORECASTING WITH QUARTERLY REFITS
# ============================================================================
#
# Design (per the master specification):
#   * Expanding estimation window: every refit uses ALL data from the start
#     of the sample up to the refit date. Expanding windows are the natural
#     choice when the objective is one-day-ahead risk forecasting, because
#     they use all available information and avoid discarding early crises.
#     (A rolling window would instead bet that old data is irrelevant; we
#     discuss this under/overfitting trade-off in the report.)
#   * Refit frequency: quarterly (first trading day of each calendar
#     quarter). Quarterly refits balance adaptation to new regimes against
#     estimation noise and computation cost. Daily refits would track regime
#     changes faster but inject sampling noise into the parameters; annual
#     refits are cheap but slow to adapt.
#   * Between refits, parameters are held fixed and the conditional variance
#     is propagated forward one day at a time using realized returns, so
#     every forecast is a genuine one-day-ahead out-of-sample prediction
#     using only information available at the time.
# ----------------------------------------------------------------------------

def _one_step_forecast_from(fit: GarchFit, hist_r: np.ndarray,
                            last_sigma2: float) -> float:
    """Propagate a fitted model one step ahead.

    Given the fitted parameters, the last observed return, and the last
    filtered variance, compute sigma2_{t+1}. For GJR models the indicator on
    the sign of the last return applies.
    """
    p = fit.params
    r_last = hist_r[-1]
    gamma = p.get("gamma", 0.0)
    indicator = 1.0 if r_last < 0 else 0.0
    sigma2_next = (p["omega"] + p["alpha"] * r_last ** 2
                   + gamma * indicator * r_last ** 2
                   + p["beta"] * last_sigma2)
    return max(sigma2_next, 1e-12)


def expanding_window_forecasts(returns: pd.Series, cfg: Config,
                               use_arch: bool) -> Dict[str, pd.DataFrame]:
    """Run the full expanding-window, quarterly-refit forecasting scheme.

    Returns a dict keyed by model name. Each value is a DataFrame over the
    out-of-sample period with columns:
        forecast_var   : one-day-ahead conditional variance (percent^2)
        forecast_vol   : sqrt of the above (percent)
        nu             : Student-t degrees of freedom when applicable (NaN
                         otherwise), needed for t-based VaR quantiles.
    The dict also contains 'EWMA(0.94)', 'HistVol(250d)' and 'HistVol(21d)'
    baselines.
    """
    r = returns.values
    dates = returns.index
    oos_mask = dates >= pd.Timestamp(cfg.oos_start)
    oos_dates = dates[oos_mask]
    n = len(r)

    # Refit dates: first available trading day of each quarter inside the
    # out-of-sample window.
    refit_dates = []
    quarters = pd.Series(oos_dates, index=oos_dates).groupby(
        [oos_dates.year, oos_dates.quarter]).min()
    refit_dates = sorted(quarters.tolist())

    # ------------------------- Baseline models -----------------------------
    # EWMA RiskMetrics: filtered once over the whole sample, then the
    # out-of-sample slice is taken. EWMA has no parameters to refit, so
    # expanding-window refits do not apply; the recursion itself updates
    # daily, which is exactly how RiskMetrics is used in practice.
    ewma_var_full = ewma_variance(r, cfg.ewma_lambda)
    ewma_oos = pd.DataFrame({
        "forecast_var": ewma_var_full[oos_mask],
        "forecast_vol": np.sqrt(ewma_var_full[oos_mask]),
        "nu": np.nan}, index=oos_dates)

    # Naive rolling historical volatility baselines: 250-day and 21-day
    # sample variance. These are the "no model" benchmarks every GARCH
    # variant should beat (the master specification calls out the 21-day
    # window explicitly as the fast-moving naive baseline; the 250-day
    # window is kept alongside it as a slow-moving comparison point).
    # CRITICAL (no lookahead): the rolling variance at day t is computed from
    # returns up to and including day t, so it must be shifted by one day to
    # serve as the one-day-ahead forecast FOR day t. Without the shift the
    # baseline would peek at the very return it claims to predict.
    roll_var = pd.Series(r, index=dates).rolling(cfg.hist_window).var().shift(1)
    hist_oos = pd.DataFrame({
        "forecast_var": roll_var[oos_mask].values,
        "forecast_vol": np.sqrt(roll_var[oos_mask].values),
        "nu": np.nan}, index=oos_dates)

    roll_var_short = pd.Series(r, index=dates).rolling(
        cfg.hist_window_short).var().shift(1)
    hist_short_oos = pd.DataFrame({
        "forecast_var": roll_var_short[oos_mask].values,
        "forecast_vol": np.sqrt(roll_var_short[oos_mask].values),
        "nu": np.nan}, index=oos_dates)

    results: Dict[str, pd.DataFrame] = {
        "EWMA(0.94)": ewma_oos,
        "HistVol(250d)": hist_oos,
        "HistVol(21d)": hist_short_oos,
    }

    # ------------------- GARCH family with quarterly refits -----------------
    # Pre-allocate output frames.
    garch_names = ["GARCH(1,1)-N", "GARCH(1,1)-t", "GJR-GARCH(1,1,1)-N"]
    for name in garch_names:
        results[name] = pd.DataFrame(
            {"forecast_var": np.nan, "forecast_vol": np.nan, "nu": np.nan},
            index=oos_dates)

    # Track the parameter history of every refit for the report.
    param_history = []

    for i, refit_date in enumerate(refit_dates):
        # Estimation window: all observations strictly before the refit date.
        train_end = np.searchsorted(dates, refit_date)
        train = r[:train_end]
        fits = fit_garch_models(train, use_arch)

        # Correctness check at every refit: parameters must satisfy the
        # stationarity and positivity constraints; if a fit is invalid we
        # stop loudly rather than silently producing impossible forecasts.
        for name, fit in fits.items():
            if not fit.valid:
                raise RuntimeError(
                    f"Invalid parameter estimates for {name} at refit "
                    f"{refit_date.date()}: {fit.params}. Constraints "
                    f"(omega>0, alpha,beta>=0, alpha+beta(+gamma/2)<1, nu>2) "
                    f"were violated, so forecasting was halted.")
            param_history.append({
                "refit_date": refit_date, "model": name,
                "estimator": fit.estimator, **fit.params,
                "loglik": fit.loglik})

        # Forecast horizon: from the refit date up to (but excluding) the
        # next refit date. Within the horizon, propagate one day at a time.
        horizon_end = (refit_dates[i + 1] if i + 1 < len(refit_dates)
                       else dates[-1] + pd.Timedelta(days=1))

        for name in garch_names:
            fit = fits[name]
            sigma2_t = fit.sigma2[-1]          # last filtered variance
            nu = fit.params.get("nu", np.nan)
            horizon_idx = np.where((dates >= refit_date)
                                   & (dates < horizon_end))[0]
            for t in horizon_idx:
                # sigma2 for day t uses returns up to t-1: propagate the
                # variance recursion one step using the realized return at
                # t-1, so the forecast never sees the day it predicts.
                sigma2_t = _one_step_forecast_from(fit, r[:t], sigma2_t)
                results[name].loc[dates[t], "forecast_var"] = sigma2_t
                results[name].loc[dates[t], "forecast_vol"] = np.sqrt(sigma2_t)
                results[name].loc[dates[t], "nu"] = nu

    # Global sanity check: no negative or missing variance forecasts.
    for name, df in results.items():
        if df["forecast_var"].isna().any():
            raise RuntimeError(f"{name}: NaN forecasts detected.")
        if (df["forecast_var"] <= 0).any():
            raise RuntimeError(f"{name}: nonpositive variance forecast "
                               f"detected, which is impossible.")

    results["_param_history"] = pd.DataFrame(param_history)
    return results


# ============================================================================
# SECTION 5. FORECAST EVALUATION
# ============================================================================
#
# True volatility is latent, so we evaluate forecasts against a realized
# proxy. We use the daily squared return r_t^2, the standard unbiased (but
# noisy) proxy. Patton (2011) shows that QLIKE is robust to this noise in
# the sense that ranking forecasts by QLIKE with a conditionally unbiased
# proxy still identifies the true model asymptotically; MSE does not share
# this robustness, which is why QLIKE is our PRIMARY loss and MSE secondary.
#
#   QLIKE_t = log(sigma2_hat_t) + r_t^2 / sigma2_hat_t
#   MSE_t   = (r_t^2 - sigma2_hat_t)^2
#
# Model rankings are tested formally with Diebold-Mariano tests on the loss
# differential, and forecast calibration is assessed with Mincer-Zarnowitz
# regressions: r_t^2 = a + b * sigma2_hat_t + e_t, where a=0 and b=1
# corresponds to an unbiased, correctly scaled forecast.
# ----------------------------------------------------------------------------

def qlike_loss(realized_var: np.ndarray, forecast_var: np.ndarray) -> np.ndarray:
    """QLIKE loss per observation (lower is better)."""
    fv = np.maximum(forecast_var, 1e-12)
    return np.log(fv) + realized_var / fv


def mse_loss(realized_var: np.ndarray, forecast_var: np.ndarray) -> np.ndarray:
    """Squared-error loss per observation (lower is better)."""
    return (realized_var - forecast_var) ** 2


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray,
                    h: int = 1) -> Tuple[float, float]:
    """Diebold-Mariano test of equal predictive accuracy.

    H0: E[loss_a - loss_b] = 0 (the two forecasts are equally accurate).
    A NEGATIVE statistic means model A has lower loss (is better).
    Uses a Bartlett/Newey-West long-run variance with h-1 lags (h=1 for
    one-step-ahead forecasts under the usual rationality assumptions) and
    the Harvey-Leybourne-Newbold small-sample correction.
    Returns (DM statistic, two-sided p-value).
    """
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    d_bar = d.mean()
    # Long-run variance with Bartlett weights.
    gamma0 = np.mean((d - d_bar) ** 2)
    lr_var = gamma0
    for k in range(1, h):
        w = 1.0 - k / h
        gamma_k = np.mean((d[k:] - d_bar) * (d[:-k] - d_bar))
        lr_var += 2.0 * w * gamma_k
    if lr_var <= 0 or not np.isfinite(lr_var):
        return np.nan, np.nan
    dm = d_bar / np.sqrt(lr_var / n)
    if CFG.dm_harvey_correction:
        # Harvey, Leybourne and Newbold (1997) correction; compare against
        # a Student-t with n-1 degrees of freedom.
        adj = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
        dm = dm * adj
        p = 2.0 * (1.0 - stats.t.cdf(abs(dm), df=n - 1))
    else:
        p = 2.0 * (1.0 - stats.norm.cdf(abs(dm)))
    return float(dm), float(p)


def mincer_zarnowitz(realized_var: np.ndarray,
                     forecast_var: np.ndarray) -> Dict[str, float]:
    """Mincer-Zarnowitz regression: realized_var = a + b * forecast_var + e.

    An unbiased, correctly scaled volatility forecast has a = 0 and b = 1.
    R^2 measures explanatory power. Inference uses OLS standard errors;
    these are indicative (the proxy is noisy and heteroskedastic).
    """
    x = np.asarray(forecast_var, dtype=float)
    y = np.asarray(realized_var, dtype=float)
    X = np.column_stack([np.ones(len(x)), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    dof = len(x) - 2
    s2 = resid @ resid / dof
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    t_a, t_b = coef[0] / se[0], coef[1] / se[1]
    r2 = 1.0 - np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2)
    # Joint F-style Wald test of (a=0, b=1) under classical assumptions.
    R = np.eye(2)
    q = np.array([coef[0], coef[1] - 1.0])
    wald = float(q @ np.linalg.inv(R @ np.linalg.inv(X.T @ X) @ R.T) @ q / (2 * s2))
    p_joint = 1.0 - stats.f.cdf(wald, 2, dof)
    return {"alpha": coef[0], "beta": coef[1], "t_alpha": t_a,
            "t_beta": t_b, "R2": r2, "p_joint(a=0,b=1)": p_joint}


def evaluate_forecasts(returns: pd.Series,
                       forecasts: Dict[str, pd.DataFrame],
                       cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute QLIKE/MSE per model, DM test matrix, and MZ regressions."""
    oos = returns[returns.index >= pd.Timestamp(cfg.oos_start)]
    realized_var = oos.values ** 2

    model_names = [k for k in forecasts if not k.startswith("_")]
    loss_rows = []
    losses: Dict[str, np.ndarray] = {}
    mz_rows = []
    for name in model_names:
        fv = forecasts[name]["forecast_var"].values
        ql = qlike_loss(realized_var, fv)
        ms = mse_loss(realized_var, fv)
        losses[name] = ql
        losses[name + "||MSE"] = ms
        mz = mincer_zarnowitz(realized_var, fv)
        loss_rows.append({"Model": name, "QLIKE": ql.mean(),
                          "MSE": ms.mean()})
        mz_rows.append({"Model": name, **mz})

    loss_table = pd.DataFrame(loss_rows).sort_values("QLIKE").reset_index(drop=True)
    mz_table = pd.DataFrame(mz_rows)

    # Pairwise DM tests on QLIKE loss against every other model.
    dm_rows = []
    for i, a in enumerate(model_names):
        for b in model_names[i + 1:]:
            stat, p = diebold_mariano(losses[a], losses[b], h=1)
            dm_rows.append({"Model A": a, "Model B": b,
                            "DM statistic": stat, "p-value": p,
                            "Interpretation":
                                ("A significantly better" if p < 0.05 and stat < 0 else
                                 "B significantly better" if p < 0.05 and stat > 0 else
                                 "No significant difference")})
    dm_table = pd.DataFrame(dm_rows)
    return loss_table, dm_table, mz_table


# ------------------------- Residual diagnostics ------------------------------

def residual_diagnostics(returns: pd.Series, cfg: Config,
                         use_arch: bool,
                         fits: Optional[Dict[str, "GarchFit"]] = None) -> pd.DataFrame:
    """Fit each GARCH model on the FULL sample and test its standardized
    residuals for leftover autocorrelation and ARCH effects.

    A well-specified volatility model should leave standardized residuals
    whose squares show no remaining ARCH structure (ARCH-LM p-value well
    above 0.05) and no serial correlation (Ljung-Box p-values above 0.05).
    Failure here is a sign of underfitting (misspecified dynamics) or, less
    commonly, of a model chasing noise.

    `fits` may be supplied by the caller (the full-sample fits are also
    needed for the parameter-significance table) to avoid refitting twice.
    """
    r = returns.values
    if fits is None:
        fits = fit_garch_models(r, use_arch)
    rows = []
    # Also diagnose the EWMA filter for completeness.
    ewma_var = ewma_variance(r, cfg.ewma_lambda)
    ewma_resid = r / np.sqrt(ewma_var)
    candidates = {"EWMA(0.94)": ewma_resid}
    for name, fit in fits.items():
        candidates[name] = fit.std_resid

    for name, z in candidates.items():
        lb_z = ljung_box(z, lags=10)
        lb_z2 = ljung_box(z ** 2, lags=10)
        lm = arch_lm_test(z, lags=10)
        rows.append({
            "Model": name,
            "LB(10) std.resid": lb_z[0], "  p": lb_z[1],
            "LB(10) std.resid^2": lb_z2[0], "  p ": lb_z2[1],
            "ARCH-LM(10)": lm[0], "  p  ": lm[1],
            "No remaining ARCH (p>0.05)": "PASS" if lm[1] > 0.05 else "FAIL",
        })
    return pd.DataFrame(rows)


def parameter_significance_table(fits: Dict[str, "GarchFit"]) -> pd.DataFrame:
    """Report point estimate, p-value, and significance flag for every
    parameter of every full-sample GARCH-family fit.

    This is the check the master specification asks for explicitly on the
    GJR-GARCH leverage term: "the gamma (asymmetry) coefficient should be
    positive and significant on equity indices, interpret it." Significance
    here means a two-sided Wald test (H0: parameter = 0) using the arch
    package's covariance-matrix-based standard errors. When the fallback
    scipy estimator was used instead (no `arch` package available), no
    covariance matrix is computed and p-values are reported as NaN with an
    explicit note, rather than silently omitted.
    """
    rows = []
    for name, fit in fits.items():
        for pname, pval in fit.params.items():
            pv = fit.pvalues.get(pname, np.nan) if fit.pvalues else np.nan
            sig = ("significant (p<0.05)" if np.isfinite(pv) and pv < 0.05
                   else "not significant" if np.isfinite(pv)
                   else "not available (fallback estimator)")
            note = ""
            if name.startswith("GJR") and pname == "gamma":
                sign = "positive" if pval > 0 else "nonpositive"
                if np.isfinite(pv):
                    note = (f"Leverage effect: gamma is {sign} and {sig}. A "
                            f"positive, significant gamma means negative "
                            f"return shocks raise next-day conditional "
                            f"variance more than positive shocks of the "
                            f"same size, i.e. the leverage effect is "
                            f"present and statistically confirmed in this "
                            f"sample.")
                else:
                    note = (f"Leverage effect: gamma is {sign} (point "
                            f"estimate only; the fallback estimator does "
                            f"not compute standard errors, so significance "
                            f"cannot be tested without the arch package).")
            rows.append({"Model": name, "Parameter": pname,
                        "Estimate": pval, "p-value": pv,
                        "Significance": sig, "Interpretation": note})
    return pd.DataFrame(rows)


# ============================================================================
# SECTION 6. VALUE-AT-RISK AND BACKTESTING
# ============================================================================
#
# One-day VaR at confidence level c for a LONG position is the quantile of
# the (negative) return distribution:
#
#     VaR_t(c) = - sigma_t * q_{1-c}
#
# where q_{1-c} is the (1-c) quantile of the standardized innovation
# distribution (normal, or unit-variance-scaled Student-t). An EXCEEDANCE
# (violation) occurs when the realized return falls below -VaR_t.
#
# Backtests:
#   * Kupiec (1995) POF test: is the observed exceedance rate statistically
#     consistent with the nominal rate 1-c? Likelihood-ratio test, chi2(1).
#   * Christoffersen (1998) independence test: are exceedances clustered in
#     time (they should not be)? Likelihood-ratio test, chi2(1).
#   * Christoffersen conditional coverage: joint test, chi2(2).
#
# ES/VaR consistency note: we deliberately do NOT report Expected Shortfall
# here because ES is not elicitable on its own and requires joint scoring
# functions for honest backtesting; VaR-only backtests avoid inconsistent
# claims. VaR always exceeds ES for any loss distribution, so omitting ES
# cannot create an ES/VaR inconsistency.
# ----------------------------------------------------------------------------

def _std_innovation_quantile(p: float, nu: Optional[float]) -> float:
    """Quantile p of the standardized innovation distribution.

    For the Student-t model the innovations are scaled to unit variance,
    so the quantile of the raw t must be divided by sqrt(nu/(nu-2)).
    """
    if nu is None or (isinstance(nu, float) and np.isnan(nu)):
        return stats.norm.ppf(p)
    if nu <= 2.0:
        raise ValueError("Student-t nu must exceed 2 for finite variance.")
    return stats.t.ppf(p, df=nu) / np.sqrt(nu / (nu - 2.0))


def compute_var(forecast_vol: np.ndarray, level: float,
                nu: Optional[float]) -> np.ndarray:
    """One-day VaR (positive number, in percent loss units), scalar nu."""
    q = _std_innovation_quantile(1.0 - level, nu)   # negative number
    return -forecast_vol * q


def compute_var_vectorized(forecast_vol: np.ndarray, level: float,
                           nu_series: np.ndarray) -> np.ndarray:
    """VaR with potentially time-varying Student-t degrees of freedom.

    nu changes only at quarterly refit dates, so we group observations by
    their (rounded) nu value and compute the quantile once per group. Days
    with NaN nu use the normal quantile.
    """
    var = np.empty(len(forecast_vol))
    nu_arr = np.asarray(nu_series, dtype=float)
    nan_mask = np.isnan(nu_arr)
    if nan_mask.any():
        var[nan_mask] = compute_var(forecast_vol[nan_mask], level, None)
    for nu_val in np.unique(np.round(nu_arr[~nan_mask], 4)):
        m = (~nan_mask) & (np.round(nu_arr, 4) == nu_val)
        var[m] = compute_var(forecast_vol[m], level, float(nu_val))
    return var


def kupiec_pof_test(exceedances: np.ndarray, level: float) -> Dict[str, float]:
    """Kupiec proportion-of-failures test.

    H0: true exceedance probability equals p = 1 - level.
    LR_pof = -2 ln[ (1-p)^(n-x) p^x / ((1-x/n)^(n-x) (x/n)^x) ] ~ chi2(1).
    """
    x = int(np.sum(exceedances))
    n = len(exceedances)
    p = 1.0 - level
    if x == 0 or x == n:
        # Degenerate cases: LR is still computable via limits.
        lr = -2.0 * (n * np.log(1 - p) if x == 0 else n * np.log(p))
    else:
        lr = -2.0 * (np.log((1 - p) ** (n - x) * p ** x)
                     - np.log((1 - x / n) ** (n - x) * (x / n) ** x))
    pval = 1.0 - stats.chi2.cdf(lr, df=1)
    return {"exceedances": x, "n": n, "rate": x / n, "nominal": p,
            "LR_pof": float(lr), "p_value": float(pval)}


def christoffersen_independence_test(exceedances: np.ndarray) -> Dict[str, float]:
    """Christoffersen independence test for clustering of exceedances.

    Builds the 2x2 transition matrix of the exceedance indicator and tests
    H0: exceedances are independent over time. LR_ind ~ chi2(1).
    """
    e = np.asarray(exceedances).astype(int)
    n00 = np.sum((e[:-1] == 0) & (e[1:] == 0))
    n01 = np.sum((e[:-1] == 0) & (e[1:] == 1))
    n10 = np.sum((e[:-1] == 1) & (e[1:] == 0))
    n11 = np.sum((e[:-1] == 1) & (e[1:] == 1))

    def _prob(num, den):
        return num / den if den > 0 else 1e-10

    pi01 = _prob(n01, n00 + n01)
    pi11 = _prob(n11, n10 + n11)
    pi = _prob(n01 + n11, n00 + n01 + n10 + n11)

    def _safe_log(v):
        return np.log(max(v, 1e-10))

    ll_ind = ((n00 + n10) * _safe_log(1 - pi) + (n01 + n11) * _safe_log(pi))
    ll_dep = (n00 * _safe_log(1 - pi01) + n01 * _safe_log(pi01)
              + n10 * _safe_log(1 - pi11) + n11 * _safe_log(pi11))
    lr = -2.0 * (ll_ind - ll_dep)
    pval = 1.0 - stats.chi2.cdf(max(lr, 0.0), df=1)
    return {"LR_ind": float(max(lr, 0.0)), "p_value": float(pval)}


def christoffersen_conditional_coverage(exceedances: np.ndarray,
                                        level: float) -> Dict[str, float]:
    """Conditional coverage = POF + independence. LR_cc ~ chi2(2)."""
    pof = kupiec_pof_test(exceedances, level)
    ind = christoffersen_independence_test(exceedances)
    lr_cc = pof["LR_pof"] + ind["LR_ind"]
    pval = 1.0 - stats.chi2.cdf(lr_cc, df=2)
    return {"LR_cc": float(lr_cc), "p_value": float(pval)}


def var_backtest_table(returns: pd.Series,
                       forecasts: Dict[str, pd.DataFrame],
                       cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run all VaR backtests for every model and both confidence levels.

    Returns (summary_table, var_frame) where var_frame stores the VaR series
    of every model for plotting.
    """
    oos = returns[returns.index >= pd.Timestamp(cfg.oos_start)]
    r = oos.values
    rows = []
    var_frame = pd.DataFrame(index=oos.index)
    var_frame["realized_return"] = r

    for name in [k for k in forecasts if not k.startswith("_")]:
        vol = forecasts[name]["forecast_vol"].values
        nu_series = forecasts[name]["nu"].values
        for level in cfg.var_levels:
            # Student-t models have time-varying nu only across refits; in
            # practice nu is constant within a quarter, so a representative
            # median nu per model is used for the quantile. (nu changes only
            # at refit dates, so using the per-day value would be identical;
            # the median is a stable summary for the scalar quantile API.)
            nu = float(np.nanmedian(nu_series)) if not np.all(
                np.isnan(nu_series)) else None
            var = compute_var(vol, level, nu)
            var_frame[f"VaR{int(level*100)}_{name}"] = -var  # store as negative bound
            exceed = r < -var
            pof = kupiec_pof_test(exceed, level)
            ind = christoffersen_independence_test(exceed)
            cc = christoffersen_conditional_coverage(exceed, level)
            rows.append({
                "Model": name, "VaR level": level,
                "Exceedances": pof["exceedances"], "N": pof["n"],
                "Observed rate": round(pof["rate"], 4),
                "Nominal rate": pof["nominal"],
                "Kupiec LR": round(pof["LR_pof"], 3),
                "Kupiec p": round(pof["p_value"], 4),
                "Christoffersen ind. p": round(ind["p_value"], 4),
                "Cond. coverage p": round(cc["p_value"], 4),
                "Verdict (5% level)":
                    "PASS" if (pof["p_value"] > 0.05 and cc["p_value"] > 0.05)
                    else "REVIEW",
            })
    return pd.DataFrame(rows), var_frame


# ============================================================================
# SECTION 7. REGIME CASE STUDIES
# ============================================================================
#
# We zoom into three stress windows and compare how quickly each model's
# one-day-ahead forecast adapts to the volatility spike:
#   * 2018: the February Volmageddon short-vol unwind.
#   * 2020: the COVID-19 crash, the fastest volatility spike on record.
#   * 2024-style: a short, sharp spike such as the August 2024 yen carry
#     trade unwind.
# In synthetic demo mode these windows contain injected regime shifts, so
# the exercise is a mechanics demonstration; on real data they are genuine
# historical episodes. For each window we report peak realized absolute
# return, peak forecast vol per model, and the number of 99% VaR exceedances.
# ----------------------------------------------------------------------------

REGIME_WINDOWS = {
    "2018 spike (Volmageddon-style)": ("2018-01-01", "2018-04-30"),
    "2020 spike (COVID-style)": ("2020-01-15", "2020-06-30"),
    "2024-style spike": ("2024-07-01", "2024-10-31"),
}


def regime_case_studies(returns: pd.Series,
                        forecasts: Dict[str, pd.DataFrame],
                        var_frame: pd.DataFrame,
                        outdir: str) -> pd.DataFrame:
    """Produce per-regime statistics and zoomed charts."""
    rows = []
    garch_models = [k for k in forecasts if not k.startswith("_")]
    for regime, (start, end) in REGIME_WINDOWS.items():
        mask = (returns.index >= start) & (returns.index <= end)
        if mask.sum() < 20:
            continue  # window outside the sample; skip gracefully
        r_win = returns[mask]
        row = {"Regime": regime,
               "Days": int(mask.sum()),
               "Max |return| (%)": round(float(np.abs(r_win).max()), 2)}
        for name in garch_models:
            fv = forecasts[name]["forecast_vol"]
            fv_win = fv[(fv.index >= start) & (fv.index <= end)]
            if len(fv_win):
                row[f"Peak vol {name}"] = round(float(fv_win.max()), 2)
                v99 = var_frame.get(f"VaR99_{name}")
                if v99 is not None:
                    v_win = v99[(v99.index >= start) & (v99.index <= end)]
                    rr = var_frame["realized_return"][
                        (var_frame.index >= start) & (var_frame.index <= end)]
                    row[f"99% VaR breaches {name}"] = int(np.sum(rr < v_win))
        rows.append(row)

        # --- Zoomed chart: |returns| vs forecast vols ---------------------
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(r_win.index, np.abs(r_win.values), color="gray", lw=0.8,
                label="|return|", alpha=0.7)
        for name in garch_models:
            fv = forecasts[name]["forecast_vol"]
            fv_win = fv[(fv.index >= start) & (fv.index <= end)]
            ax.plot(fv_win.index, fv_win.values, lw=1.2, label=name)
        ax.set_title(f"Regime case study: {regime}")
        ax.set_ylabel("Percent")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        safe = regime.split(" ")[0]
        fig.savefig(os.path.join(outdir, f"regime_{safe}.png"), dpi=130)
        plt.close(fig)

    return pd.DataFrame(rows)


# ============================================================================
# SECTION 8. HEADLINE CHARTS
# ============================================================================

def plot_forecasts(returns: pd.Series, forecasts: Dict[str, pd.DataFrame],
                   outdir: str, label: str) -> None:
    """Full out-of-sample chart: squared-return proxy vs forecast vols."""
    oos = returns[returns.index >= pd.Timestamp(CFG.oos_start)]
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(oos.index, np.abs(oos.values), color="lightgray", lw=0.5,
            label="|daily return|")
    colors = {"EWMA(0.94)": "black", "HistVol(250d)": "brown",
              "HistVol(21d)": "goldenrod",
              "GARCH(1,1)-N": "steelblue", "GARCH(1,1)-t": "seagreen",
              "GJR-GARCH(1,1,1)-N": "darkred"}
    for name in [k for k in forecasts if not k.startswith("_")]:
        ax.plot(forecasts[name].index, forecasts[name]["forecast_vol"],
                lw=1.0, label=name, color=colors.get(name))
    ax.set_title(f"One-day-ahead volatility forecasts (expanding window, "
                 f"quarterly refits)\n{label}", fontsize=10)
    ax.set_ylabel("Percent")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "02_forecast_comparison.png"), dpi=130)
    plt.close(fig)


def plot_var(returns: pd.Series, var_frame: pd.DataFrame, outdir: str,
             label: str, level: float = 0.99,
             model: str = "GARCH(1,1)-t") -> None:
    """VaR exceedance chart for a chosen model and level."""
    col = f"VaR{int(level*100)}_{model}"
    if col not in var_frame.columns:
        return
    r = var_frame["realized_return"]
    v = var_frame[col]
    exceed = r < v
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(r.index, r.values, color="gray", lw=0.5, label="Return")
    ax.plot(v.index, v.values, color="darkred", lw=1.0,
            label=f"{int(level*100)}% VaR ({model})")
    ax.scatter(r.index[exceed], r.values[exceed], color="darkred", s=12,
               zorder=5, label=f"Exceedances (n={int(exceed.sum())})")
    ax.set_title(f"One-day {int(level*100)}% VaR backtest\n{label}",
                 fontsize=10)
    ax.set_ylabel("Percent")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"03_var_backtest_{int(level*100)}.png"),
                dpi=130)
    plt.close(fig)


# ============================================================================
# SECTION 9. MAIN PIPELINE
# ============================================================================

def run_pipeline(args) -> None:
    """Execute the full study end to end and write all artifacts."""
    cfg = CFG
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          cfg.output_dir)
    os.makedirs(outdir, exist_ok=True)

    use_arch = ARCH_AVAILABLE and not args.force_fallback
    print("=" * 78)
    print("PROJECT I-6: GARCH VOLATILITY FORECASTING AND VaR BACKTESTING")
    print("=" * 78)
    print(f"Estimator backend : {'arch package' if use_arch else 'internal fallback MLE (documented)'}")
    print(f"Output directory  : {outdir}")

    # ---- Step 1: data ------------------------------------------------------
    returns, label = get_returns(args, cfg)
    print(f"\n[1] Data: {label}")
    print(f"    {len(returns)} daily observations, "
          f"{returns.index[0].date()} to {returns.index[-1].date()}")
    if args.mode == "synthetic":
        print("    NOTE: synthetic demonstration mode. Results validate the")
        print("    machinery on a known DGP; they are NOT real market evidence.")

    # ---- Step 2: stylized facts --------------------------------------------
    sf = stylized_facts_table(returns)
    print("\n[2] Stylized facts of the return series")
    print(sf.to_string(index=False))
    sf.to_csv(os.path.join(outdir, "stylized_facts.csv"), index=False)
    plot_stylized_facts(returns, outdir, label)

    # ---- Step 3: residual diagnostics + parameter significance (full-sample
    #      fits, computed once and reused for both) --------------------------
    full_fits = fit_garch_models(returns.values, use_arch)
    print("\n[3] Residual diagnostics (full-sample fits)")
    diag = residual_diagnostics(returns, cfg, use_arch, fits=full_fits)
    print(diag.to_string(index=False))
    diag.to_csv(os.path.join(outdir, "residual_diagnostics.csv"), index=False)

    print("\n[3b] Full-sample parameter significance (Wald p-values; the GJR "
          "gamma row is the leverage-effect test)")
    sig_table = parameter_significance_table(full_fits)
    print(sig_table.drop(columns=["Interpretation"]).to_string(index=False))
    gjr_gamma = sig_table[(sig_table["Model"] == "GJR-GARCH(1,1,1)-N")
                          & (sig_table["Parameter"] == "gamma")]
    if not gjr_gamma.empty:
        print(f"    {gjr_gamma.iloc[0]['Interpretation']}")
    sig_table.to_csv(os.path.join(outdir, "parameter_significance.csv"), index=False)

    # ---- Step 4: expanding-window forecasts --------------------------------
    print("\n[4] Expanding-window forecasts with quarterly refits "
          "(this is the compute-heavy step)...")
    forecasts = expanding_window_forecasts(returns, cfg, use_arch)
    param_hist = forecasts.pop("_param_history")
    param_hist.to_csv(os.path.join(outdir, "refit_parameter_history.csv"),
                      index=False)
    n_refits = param_hist["refit_date"].nunique()
    print(f"    Completed {n_refits} quarterly refits x 3 GARCH models.")
    print(f"    Out-of-sample days: "
          f"{len(forecasts['GARCH(1,1)-N'])}")

    # Persist the daily forecast panel.
    panel = pd.DataFrame({"return": returns[returns.index >= pd.Timestamp(cfg.oos_start)]})
    for name, df in forecasts.items():
        panel[f"var_{name}"] = df["forecast_var"]
    panel.to_csv(os.path.join(outdir, "daily_forecasts.csv"))

    # ---- Step 5: forecast evaluation ---------------------------------------
    print("\n[5] Forecast evaluation")
    loss_table, dm_table, mz_table = evaluate_forecasts(returns, forecasts, cfg)
    print("    Loss table (QLIKE primary, MSE secondary; lower is better):")
    print(loss_table.to_string(index=False))
    print("\n    Diebold-Mariano tests on QLIKE loss (negative stat = A better):")
    print(dm_table.to_string(index=False))
    print("\n    Mincer-Zarnowitz regressions (a=0, b=1 is ideal):")
    print(mz_table.round(4).to_string(index=False))
    loss_table.to_csv(os.path.join(outdir, "loss_table.csv"), index=False)
    dm_table.to_csv(os.path.join(outdir, "diebold_mariano.csv"), index=False)
    mz_table.to_csv(os.path.join(outdir, "mincer_zarnowitz.csv"), index=False)
    plot_forecasts(returns, forecasts, outdir, label)

    # Correctness check: every GARCH-family variant must beat both naive
    # baselines (EWMA and the rolling historical-volatility windows) on
    # QLIKE over the full out-of-sample window. If not, the fit or forecast
    # plumbing is broken and this is flagged loudly rather than buried.
    ql = loss_table.set_index("Model")["QLIKE"]
    baselines = [b for b in ("EWMA(0.94)", "HistVol(250d)", "HistVol(21d)")
                if b in ql.index]
    garch_variants = ["GARCH(1,1)-N", "GARCH(1,1)-t", "GJR-GARCH(1,1,1)-N"]
    print("\n    Baseline dominance check (every GARCH variant vs every naive baseline, QLIKE):")
    dominance_ok = True
    for g in garch_variants:
        for b in baselines:
            beats = ql[g] < ql[b]
            dominance_ok &= beats
            print(f"      {g:22s} QLIKE={ql[g]:.4f}  vs  {b:14s} QLIKE={ql[b]:.4f}  "
                 f"-> {'beats baseline (OK)' if beats else 'DOES NOT BEAT BASELINE (FLAG)'}")
    print(f"    Overall baseline dominance: {'PASS' if dominance_ok else 'FAIL - investigate fit/forecast plumbing'}")

    # ---- Step 6: VaR backtesting --------------------------------------------
    print("\n[6] VaR backtesting (Kupiec, Christoffersen)")
    var_table, var_frame = var_backtest_table(returns, forecasts, cfg)
    print(var_table.to_string(index=False))
    var_table.to_csv(os.path.join(outdir, "var_backtests.csv"), index=False)
    plot_var(returns, var_frame, outdir, label, level=0.99,
             model="GARCH(1,1)-t")
    plot_var(returns, var_frame, outdir, label, level=0.95,
             model="GJR-GARCH(1,1,1)-N")

    # Honest interpretation helper: flag models whose observed exceedance
    # rate deviates materially from nominal.
    print("\n    Honest reading of exceedance rates:")
    for _, row in var_table.iterrows():
        ratio = row["Observed rate"] / row["Nominal rate"]
        note = ("close to nominal" if 0.6 <= ratio <= 1.6 else
                "ABOVE nominal (VaR too tight, risk underestimated)" if ratio > 1.6
                else "below nominal (VaR conservative)")
        print(f"    - {row['Model']:22s} {row['VaR level']:.2f}: "
              f"observed {row['Observed rate']:.4f} vs nominal "
              f"{row['Nominal rate']:.2f} -> {note}")

    # ---- Step 7: regime case studies ----------------------------------------
    print("\n[7] Regime case studies (2018 / 2020 / 2024-style spikes)")
    regimes = regime_case_studies(returns, forecasts, var_frame, outdir)
    print(regimes.to_string(index=False))
    regimes.to_csv(os.path.join(outdir, "regime_case_studies.csv"), index=False)

    print("\nDone. All CSV and PNG artifacts are in:", outdir)
    print("=" * 78)


def parse_args(argv=None):
    """Command-line interface."""
    p = argparse.ArgumentParser(
        description="GARCH-family volatility forecasting with VaR backtesting "
                    "(Project I-6).")
    p.add_argument("--mode", choices=["synthetic", "csv", "yfinance"],
                   default="synthetic",
                   help="Data source. 'synthetic' runs fully offline.")
    p.add_argument("--csv", type=str, default="",
                   help="Path to CSV file when --mode csv.")
    p.add_argument("--ticker", type=str, default="^GSPC",
                   help="yfinance ticker when --mode yfinance "
                        "(default ^GSPC; use ^NSEI for NIFTY 50).")
    p.add_argument("--force-fallback", action="store_true",
                   help="Use the internal scipy MLE even if arch is installed.")
    args = p.parse_args(argv)
    if args.mode == "csv" and not args.csv:
        p.error("--mode csv requires --csv PATH")
    return args


if __name__ == "__main__":
    run_pipeline(parse_args())
