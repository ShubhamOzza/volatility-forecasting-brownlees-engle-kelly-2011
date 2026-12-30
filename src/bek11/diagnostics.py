"""Checks before and after modelling: is there volatility clustering to forecast (Tsay 2010, Section 3.3.1), and do
the fitted model's standardised residuals look like the iid shocks the model assumes?"""
from __future__ import annotations

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.stats import kurtosis, skew
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch


def clustering(r: pd.Series, lb_lags: list[int], arch_lags: int) -> dict:
    """Ljung-Box on returns and on squared returns (McLeod-Li), and Engle's ARCH-LM test."""
    x = r - r.mean()
    lb_r = acorr_ljungbox(r, lags=lb_lags)
    lb_r2 = acorr_ljungbox(x ** 2, lags=lb_lags)
    lm, lm_p, _, _ = het_arch(x, nlags=arch_lags)
    return {
        "n": int(len(r)), "mean": float(r.mean()), "std": float(r.std()), "skew": float(skew(r)),
        "excess_kurtosis": float(kurtosis(r)),
        "lb_r": {str(k): {"Q": float(lb_r.loc[k, "lb_stat"]), "p": float(lb_r.loc[k, "lb_pvalue"])} for k in lb_lags},
        "lb_r2": {str(k): {"Q": float(lb_r2.loc[k, "lb_stat"]), "p": float(lb_r2.loc[k, "lb_pvalue"])} for k in lb_lags},
        "arch_lm": {"LM": float(lm), "p": float(lm_p), "lags": arch_lags},
        "acf_r2_1": float((x ** 2).autocorr(1)), "acf_r_1": float(r.autocorr(1)),
    }


def residual_check(r: pd.Series, lb_lags: list[int]) -> dict:
    """Fit TARCH on r and test its standardised residuals z = r / sqrt(h)."""
    res = arch_model(r, mean="Zero", vol="GARCH", p=1, o=1, q=1).fit(disp="off", show_warning=False)
    z = (r / res.conditional_volatility).dropna()
    lb = acorr_ljungbox(z ** 2, lags=lb_lags)
    lb_raw = acorr_ljungbox((r - r.mean()) ** 2, lags=lb_lags)
    return {
        "params": {k: float(v) for k, v in res.params.items()},
        "persistence": float(res.params["alpha[1]"] + res.params["gamma[1]"] / 2 + res.params["beta[1]"]),
        "z_std": float(z.std()), "z_skew": float(skew(z)), "z_excess_kurtosis": float(kurtosis(z)),
        "lb_z2": {str(k): {"Q": float(lb.loc[k, "lb_stat"]), "p": float(lb.loc[k, "lb_pvalue"])} for k in lb_lags},
        "lb_r2": {str(k): {"Q": float(lb_raw.loc[k, "lb_stat"]), "p": float(lb_raw.loc[k, "lb_pvalue"])} for k in lb_lags},
        "share_below_minus3": float((z < -3).mean()), "share_above_3": float((z > 3).mean()),
        "loglik": float(res.loglikelihood),
    }
