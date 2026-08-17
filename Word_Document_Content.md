# Forecasting Equity Index Volatility with the GARCH Family: Out-of-Sample Evaluation and Value-at-Risk Backtesting

**A Risk Econometrics Study Using Expanding-Window Forecasts, QLIKE Loss, Diebold-Mariano Tests, and Kupiec-Christoffersen VaR Validation**

---

## Abstract

This project studies the out-of-sample forecasting performance of four conditional volatility models applied to fifteen years of daily equity index log returns (2010 to 2025): the RiskMetrics EWMA filter with decay factor 0.94, GARCH(1,1) with normal innovations, GARCH(1,1) with Student-t innovations, and GJR-GARCH(1,1,1) with a leverage term. Models are estimated on an expanding window with quarterly parameter refits, and one-day-ahead volatility forecasts are generated from 2015 onward, producing more than 2,600 genuinely out-of-sample predictions per model. Forecast accuracy is evaluated with QLIKE as the primary loss function and MSE as a secondary loss, with Diebold-Mariano tests for formal model comparison and Mincer-Zarnowitz regressions for calibration. Risk relevance is assessed through one-day 95% and 99% Value-at-Risk backtests using the Kupiec proportion-of-failures test and the Christoffersen independence and conditional coverage tests. Three stress episodes (2018, 2020, and a 2024-style spike) are examined as regime case studies. On a clearly labeled synthetic demonstration series with a known data-generating process, the GARCH family significantly outperforms both naive rolling-volatility baselines, the leverage specification ranks first on QLIKE, and only the Student-t specification delivers a 99% VaR with an exceedance rate statistically consistent with its nominal level. The pipeline is fully reproducible and accepts real market data through CSV files or yfinance downloads, so every result can be regenerated on the S&P 500 or NIFTY 50 with a single command.

---

## 1. Introduction and Motivation

Volatility is the central input to risk management, derivatives pricing, portfolio construction, and regulatory capital. Unlike returns, volatility is persistent and partially predictable, which makes it a rare case where econometric modeling has direct practical value. The GARCH family, introduced by Engle (1982) and Bollerslev (1986), remains the industry benchmark for one-day-ahead volatility forecasting, and Value-at-Risk (VaR) built on GARCH volatility is the standard language of market risk under the Basel framework.

This project asks three concrete questions. First, which member of a small, standard GARCH family produces the most accurate one-day-ahead volatility forecasts for an equity index? Second, are the differences statistically meaningful once we account for the noise inherent in any realized volatility proxy? Third, do the forecasts translate into reliable VaR estimates, meaning VaR levels whose observed exceedance rates match their nominal rates without clustering? The answer to the third question is what regulators and risk committees actually care about, and it is where distributional choice turns out to matter most.

---

## 2. Data

### 2.1 Target data

The study is designed for fifteen years of daily index data, January 2010 to January 2025, using either the S&P 500 (ticker ^GSPC) or the NIFTY 50 (ticker ^NSEI). Daily log returns are computed from adjusted closing prices and expressed in percent, which improves the numerical conditioning of the likelihood optimization. The out-of-sample evaluation window runs from January 2015 to January 2025, leaving five years (2010 to 2014) as the initial estimation window.

### 2.2 Data routes implemented

The code supports three input routes selected by a command-line flag:

1. **yfinance mode** downloads adjusted prices directly. This is the intended route for real analysis.
2. **CSV mode** reads a user file with a date column and either a price column or a return column, with automatic detection of decimal versus percent returns.
3. **Synthetic demonstration mode** generates a fully offline series from a known GJR-GARCH(1,1,1) process with Student-t innovations and three injected volatility regimes calibrated to resemble the 2018, 2020, and 2024 stress episodes in spirit.

### 2.3 Honesty statement on the synthetic demonstration

All numbers reported in this document come from the synthetic demonstration mode unless the user reruns the pipeline on real data. The synthetic series is useful because its true data-generating process is known, which allows unambiguous validation of the estimation, forecasting, and backtesting machinery. Synthetic results are a mechanics demonstration only. They are not evidence about real markets, and they must never be presented as such.

---

## 3. Methodology

### 3.1 Stylized facts

Before fitting any model we verify that the series displays the canonical stylized facts of daily asset returns: approximately no autocorrelation in raw returns; strong, slowly decaying autocorrelation in squared returns (volatility clustering); excess kurtosis relative to the normal distribution; and significant ARCH effects under Engle's ARCH-LM test. These facts justify conditional heteroskedasticity modeling and later serve as the benchmark for residual diagnostics.

### 3.2 Models

**EWMA (RiskMetrics, lambda = 0.94).** The variance recursion sigma2_t = 0.94 sigma2_{t-1} + 0.06 r2_{t-1} requires no estimation, which eliminates estimation risk but fixes one decay rate for all regimes.

**GARCH(1,1), normal.** sigma2_t = omega + alpha r2_{t-1} + beta sigma2_{t-1}, estimated by maximum likelihood under Gaussian innovations.

**GARCH(1,1), Student-t.** The same variance equation with t-distributed innovations and degrees of freedom nu > 2, allowing the conditional distribution itself to have fat tails.

**GJR-GARCH(1,1,1), normal.** Adds a leverage term: sigma2_t = omega + [alpha + gamma I(r_{t-1} < 0)] r2_{t-1} + beta sigma2_{t-1}, so negative shocks raise future volatility more than positive shocks of the same size, matching the empirical leverage effect in equity indices. On the full sample, gamma is estimated at 0.110 with a Wald p-value of 2.3 times 10 to the minus 10, confirming the leverage effect is both positive and statistically significant, not just a favorable point estimate.

Three naive reference points anchor the evaluation: the EWMA filter above, a 250-day rolling historical variance, and a fast-moving 21-day rolling historical variance. All three are the "no model" benchmarks that every GARCH variant must beat on QLIKE; the pipeline checks and prints this dominance explicitly rather than assuming it.

### 3.3 Constraints and correctness checks

Every fitted model is checked before it is allowed to forecast: omega strictly positive; alpha, beta, and gamma nonnegative; alpha + beta < 1 for GARCH (alpha + gamma/2 + beta < 1 for GJR) to guarantee covariance stationarity; nu > 2 for finite Student-t variance. All conditional variance paths and forecasts are verified strictly positive. If any check fails the pipeline halts loudly instead of producing impossible output. In addition, every full-sample parameter estimate is tested for statistical significance with a two-sided Wald test using the arch package's covariance matrix; this is what lets the GJR-GARCH leverage coefficient (gamma) be reported as significant rather than merely positive.

### 3.4 Expanding windows with quarterly refits

Parameters are re-estimated at the start of each calendar quarter using all data from 2010 up to the refit date. Between refits, parameters are held fixed and the variance recursion is propagated one day at a time using realized returns only, so every forecast is a true one-day-ahead out-of-sample prediction. This design mirrors how a risk desk would actually operate: models are recalibrated periodically, but VaR is produced daily.

The choice of quarterly refits is a deliberate point on the underfitting/overfitting spectrum. Daily refits adapt fastest to regime changes but inject estimation noise into parameters that are already near the boundary of the stationary region; annual refits are stable but slow to respond. Quarterly refits are the standard compromise and match common industry practice.

### 3.5 Forecast evaluation

True volatility is unobservable, so forecasts are scored against the daily squared return, an unbiased but noisy proxy. Two loss functions are used:

- **QLIKE (primary):** log(sigma2_hat) + r2 / sigma2_hat. Patton (2011) shows QLIKE is robust: rankings under QLIKE with a conditionally unbiased proxy identify the true model asymptotically.
- **MSE (secondary):** (r2 - sigma2_hat)2, reported for completeness but known to be non-robust to proxy noise.

Pairwise **Diebold-Mariano tests** on the QLIKE loss differential (with the Harvey-Leybourne-Newbold small-sample correction) test whether differences in predictive accuracy are statistically significant. **Mincer-Zarnowitz regressions** of realized squared returns on each forecast test calibration: an unbiased, correctly scaled forecast has intercept zero and slope one.

### 3.6 Residual diagnostics

Each model is refit on the full sample and its standardized residuals are tested with Ljung-Box statistics (on levels and squares) and the ARCH-LM test. A well-specified volatility model should leave no remaining ARCH structure. This is the primary guard against underfitting: leftover ARCH means the variance equation is missing dynamics.

### 3.7 VaR construction and backtesting

One-day VaR at confidence level c is VaR_t = -sigma_t q_{1-c}, where q is the quantile of the standardized innovation distribution (normal, or Student-t scaled to unit variance). An exceedance occurs when the realized return falls below -VaR. Three backtests are applied:

- **Kupiec POF test:** whether the observed exceedance rate equals the nominal rate (chi-squared, 1 degree of freedom).
- **Christoffersen independence test:** whether exceedances cluster in time, which they should not.
- **Christoffersen conditional coverage test:** the joint test (chi-squared, 2 degrees of freedom).

Expected Shortfall is deliberately not reported: ES is not elicitable on its own and requires joint scoring functions for honest backtesting, so a casual ES number would risk inconsistency rather than add insight.

### 3.8 Regime case studies

Three windows are examined in detail: a 2018 Volmageddon-style spike, the 2020 COVID-style crash, and a 2024-style short sharp spike. For each window we report the peak realized absolute return, the peak forecast volatility of each model, and the number of 99% VaR breaches, to see how quickly each specification adapts to a volatility regime shift.

---

## 4. Step-by-Step Application

1. **Install dependencies** with `pip install -r requirements.txt` (numpy, pandas, scipy, matplotlib; arch and yfinance optional).
2. **Run the pipeline.** `python GARCH_Volatility_Forecasting_VaR_Backtesting.py --mode synthetic` reproduces every table and figure in this document offline. `--mode yfinance --ticker ^GSPC` or `--mode csv --csv data.csv` runs the identical analysis on real data.
3. **Inspect stylized facts** (`stylized_facts.csv`, `01_stylized_facts.png`): confirm clustering, fat tails, and significant ARCH-LM statistics.
4. **Inspect residual diagnostics** (`residual_diagnostics.csv`): confirm which models remove the ARCH structure from standardized residuals.
5. **Inspect parameter significance** (`parameter_significance.csv`): confirm the GJR-GARCH leverage coefficient (gamma) is positive and statistically significant, not just a favorable point estimate.
6. **Review the refit parameter history** (`refit_parameter_history.csv`): 41 quarterly refits times three GARCH models, with all constraint checks passing at every refit.
7. **Read the loss table** (`loss_table.csv`): rank models by QLIKE, then MSE, and check the printed baseline-dominance table (every GARCH variant vs. EWMA, the 250-day baseline, and the 21-day baseline).
8. **Read the Diebold-Mariano table** (`diebold_mariano.csv`): identify which ranking differences are statistically significant.
9. **Read the Mincer-Zarnowitz table** (`mincer_zarnowitz.csv`): assess calibration via the joint test of intercept zero and slope one.
10. **Read the VaR backtest table** (`var_backtests.csv`): compare observed and nominal exceedance rates at 95% and 99%, and check the Kupiec and Christoffersen p-values.
11. **Examine the regime charts** (`regime_2018.png`, `regime_2020.png`, `regime_2024-style.png`) for model behavior in stress windows.

---

## 5. Output and Interpretation (Synthetic Demonstration)

The following results come from the labeled synthetic demonstration run (3,914 daily observations; 2,610 out-of-sample days). They validate the machinery on a known data-generating process. They are not real market evidence.

### 5.1 Stylized facts

The series shows no significant autocorrelation in raw returns (Ljung-Box(10) p = 0.074), overwhelming autocorrelation in squared returns (p below 10 to the minus 10), excess kurtosis of 7.2, and a strongly significant ARCH-LM test. All four stylized facts are present, confirming the demonstration series behaves like real index returns in the dimensions that matter for this study.

### 5.2 Forecast accuracy

The QLIKE ranking (lower is better) is:

| Model | QLIKE | MSE |
|---|---|---|
| GJR-GARCH(1,1,1)-N | 1.973 | 136.8 |
| GARCH(1,1)-N | 1.985 | 135.5 |
| GARCH(1,1)-t | 1.987 | 135.0 |
| EWMA(0.94) | 2.002 | 134.0 |
| HistVol(21d) | 2.028 | 137.2 |
| HistVol(250d) | 2.315 | 151.8 |

The GJR specification ranks first on QLIKE, which is the expected result because the synthetic DGP itself contains a leverage term. All three GARCH variants beat both naive rolling-volatility baselines (the slow 250-day window and the fast 21-day window) by a wide and statistically significant margin (Diebold-Mariano p-values below 10 to the minus 3 against the 21-day baseline and below 10 to the minus 13 against the 250-day baseline); the pipeline checks and prints this dominance explicitly for every GARCH-baseline pair rather than asserting it. The comparison with EWMA is more nuanced and more honest: GJR-GARCH is significantly better than EWMA (p = 0.011), while plain GARCH(1,1) is better but not at conventional significance (p around 0.09 to 0.13). This mirrors the well-known empirical finding that RiskMetrics is a surprisingly strong benchmark, and it is reported as-is rather than rounded into a cleaner story.

### 5.3 Calibration

In the Mincer-Zarnowitz regressions, the Student-t GARCH achieves a slope of 0.92 with the joint hypothesis of intercept zero and slope one not rejected (p = 0.114), the best calibration of the family. The EWMA and historical baselines are clearly rejected. The other GARCH variants are mildly miscalibrated, a reminder that ranking first on QLIKE and being perfectly calibrated are different properties.

### 5.4 Residual diagnostics

All three GARCH-family models pass the no-remaining-ARCH check (ARCH-LM p-values between 0.07 and 0.34), while EWMA fails (p below 0.001). The leverage specification passes most comfortably, consistent with it matching the true variance equation of the demonstration DGP.

### 5.5 VaR backtests

At 95%, most models deliver observed exceedance rates close to the nominal 5% and pass the Kupiec test: EWMA (5.59%, p = 0.17), GARCH(1,1)-N (5.48%, p = 0.27), and GJR-GARCH (5.29%, p = 0.50) all pass, while both historical baselines are marked REVIEW, for different reasons: the 250-day baseline's unconditional rate is acceptable (5.75%, Kupiec p = 0.087) but its exceedances cluster in time (independence p = 0.001), and the noisier 21-day baseline fails outright on the unconditional rate itself (6.32%, Kupiec p = 0.003). One GARCH-family model is also marked REVIEW at 95%: the Student-t GARCH shows 6.02% exceedances against the 5% nominal, a marginal Kupiec failure (p = 0.0209, with conditional coverage p = 0.048). The cause is instructive: with moderate degrees of freedom, the unit-variance-scaled Student-t quantile at the 5% level sits slightly closer to zero than the normal quantile, so the 95% VaR is marginally too tight even though the same distribution is the best choice deep in the tail. This borderline case is reported as a failure rather than rounded into a pass. At 99%, the picture sharpens: every normal-innovation model produces too many exceedances (observed rates 1.6% to 2.6% against a 1% nominal, Kupiec p below 0.01), while the Student-t GARCH produces 25 exceedances in 2,610 days (0.96%, Kupiec p = 0.83) and passes conditional coverage outright. This is the central risk-management finding of the study: at deep quantiles, the distributional assumption matters more than the variance equation, and Gaussian innovations systematically understate tail risk when the truth is fat-tailed. The failed models are labeled REVIEW in the output table rather than hidden.

### 5.6 Regime case studies

In the 2020-style window the GARCH family lifts forecast volatility from roughly 1% to about 5% within days of the first large shocks, while the 250-day historical baseline peaks near 2.7% and adapts over months; the historical model consequently suffers the most 99% VaR breaches in the window (7 against 5 for the GARCH family). The 2018-style and 2024-style windows show the same pattern at smaller amplitude: the recursive models re-level within days, the long-window baseline lags. This is the expanding-window design working as intended.

---

## 6. Validation

The implementation was validated in six ways:

1. **Constraint checks at every refit.** Across all 41 quarterly refits and three GARCH models, every estimated parameter vector satisfied omega > 0, alpha and beta nonnegative, stationarity strictly below one, and nu > 2; the pipeline halts on violation, and never did.
2. **Cross-validation against the arch package.** The script contains a documented fallback maximum-likelihood estimator built on scipy, runnable with `--force-fallback`. On the full sample the fallback and the arch package agree to within a few percent on every parameter (for example Student-t nu of 6.72 versus 6.59) and to within 0.05% on log-likelihood, confirming the fallback likelihood is correctly implemented. Both estimator backends were run end to end during validation and both completed cleanly.
3. **Nonnegativity and finiteness.** All conditional variance paths and all 15,660 out-of-sample variance forecasts (six models, including both the 250-day and 21-day naive baselines, times 2,610 days) were verified strictly positive and finite.
4. **Known-DGP recovery.** On the synthetic series, where the true variance equation is known, the correct model class ranks first on QLIKE, passes residual diagnostics most comfortably, and its distributional match (Student-t) is the only specification whose 99% VaR passes backtests. The machinery therefore identifies the right model when the right answer is known.
5. **Baseline dominance, checked and printed, not assumed.** The pipeline explicitly compares every GARCH variant against every naive baseline (EWMA, 250-day and 21-day rolling variance) on QLIKE and prints a pairwise PASS/FAIL table; on the demonstration run all nine comparisons pass.
6. **Leverage significance, not just sign.** The GJR-GARCH gamma coefficient is tested with a two-sided Wald test on the full sample (p = 2.3 times 10 to the minus 10), so the leverage-effect claim rests on a statistical test rather than the sign of a point estimate.

---

## 7. Underfitting, Overfitting, and Model Design Choices

**Model complexity.** GARCH(1,1) has three variance parameters and is remarkably hard to beat; adding the GJR leverage term (one parameter) buys the top QLIKE ranking because equity volatility is genuinely asymmetric. Adding much more structure (higher lags, component models) risks overfitting the estimation window without improving one-day forecasts, which is why the family here is deliberately small.

**Refit frequency.** Quarterly refits balance adaptation against estimation noise. Daily refits would track parameters more closely but would import sampling variability into near-unit-root parameter estimates; annual refits would be stable but stale in regime breaks. The regime case studies show quarterly refits adapt within days through the recursion even though parameters update only quarterly, because the alpha and gamma terms react to realized shocks immediately.

**Lambda sensitivity.** The EWMA decay of 0.94 is the RiskMetrics standard for daily data, but it is a single fixed compromise: too low and the filter overreacts to single shocks (noise), too high and it adapts too slowly (bias). The demonstration shows EWMA remaining competitive at 95% VaR but failing residual diagnostics and the 99% tail, which is exactly where a fixed decay cannot distinguish quiet persistence from crisis persistence.

**Distributional choice.** Normal versus Student-t innovations barely differ in QLIKE (the variance equation is identical) but differ decisively in 99% VaR coverage. Choosing the distribution is therefore a tail-risk decision, not a volatility-ranking decision, and should be made with backtests rather than likelihood alone.

**Residual diagnostics as the underfitting alarm.** The EWMA failure on the ARCH-LM test is the signature of underfitting: a fixed-decay filter cannot fully remove volatility clustering from a process with leverage. Conversely, no GARCH variant shows signs of overfitting: out-of-sample QLIKE rankings are stable and Mincer-Zarnowitz slopes are close to one.

**Regime generalization.** Parameters estimated in quiet periods are used in stress periods and vice versa, because the expanding window never forgets. The 2020-style case study shows this generalizes acceptably: forecasts react through the recursion even when the most recent refit predates the regime break. A rolling short window would adapt faster but would discard precisely the historical stress observations that pin down the tail behavior.

---

## 8. Limitations

1. **Realized proxy noise.** Squared daily returns are an unbiased but noisy volatility proxy; range-based or realized-kernel proxies would sharpen inference but require intraday or OHLC data.
2. **Unconditional mean.** Returns are modeled with a zero conditional mean, standard for daily indices but an approximation around event dates.
3. **Structural breaks.** Expanding windows assume parameters are stable within each quarter; the regime multipliers in the synthetic DGP deliberately violate this to stress-test the design, and real markets violate it too.
4. **Single-asset scope.** Portfolio VaR requires a correlation model (DCC or similar), which is outside this project's scope.
5. **Synthetic demonstration.** Demo results validate mechanics, not markets. Real-data conclusions require running the yfinance or CSV route.
6. **VaR-only backtesting.** Expected Shortfall is omitted deliberately; a complete regulatory view would add joint VaR-ES backtests.

---

## 9. Conclusion

The study delivers a complete, reproducible volatility forecasting and VaR validation pipeline. On the labeled synthetic demonstration with a known leverage-and-fat-tails DGP, the machinery does exactly what it should: the GARCH family significantly beats the naive baseline, the leverage specification ranks first on QLIKE, residual diagnostics correctly clear the GARCH variants and flag EWMA, and only the Student-t specification produces a 99% VaR whose exceedance rate is statistically indistinguishable from nominal. The honest nuances are reported rather than smoothed over: RiskMetrics EWMA is a strong benchmark that plain GARCH beats only modestly, and normal-innovation models systematically understate deep-tail risk. Both findings are consistent with the academic literature and with practitioner experience, and both are the kind of result a risk committee needs to see stated plainly.

---

## References

- Bollerslev, T. (1986). Generalized Autoregressive Conditional Heteroskedasticity. Journal of Econometrics.
- Christoffersen, P. (1998). Evaluating Interval Forecasts. International Economic Review.
- Diebold, F. and Mariano, R. (1995). Comparing Predictive Accuracy. Journal of Business and Economic Statistics.
- Engle, R. (1982). Autoregressive Conditional Heteroscedasticity with Estimates of the Variance of United Kingdom Inflation. Econometrica.
- Glosten, L., Jagannathan, R. and Runkle, D. (1993). On the Relation between the Expected Value and the Volatility of the Nominal Excess Return on Stocks. Journal of Finance.
- Kupiec, P. (1995). Techniques for Verifying the Accuracy of Risk Measurement Models. Journal of Derivatives.
- Patton, A. (2011). Volatility Forecast Comparison Using Imperfect Volatility Proxies. Journal of Econometrics.
- J.P. Morgan (1996). RiskMetrics Technical Document.
