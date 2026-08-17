# LinkedIn Project Portfolio Entry

## Project Title

Volatility Forecasting with the GARCH Family and Value-at-Risk Backtesting: A Complete Risk Econometrics Pipeline

## Description

Can we predict tomorrow's risk today, and how would we know if we were wrong?

I built an end-to-end volatility forecasting and VaR validation framework on fifteen years of daily equity index returns (2010 to 2025, S&P 500 or NIFTY 50), designed the way a market risk desk would actually run it.

What the project does:

- Fits and compares four industry-standard volatility models: RiskMetrics EWMA (lambda 0.94), GARCH(1,1) with normal innovations, GARCH(1,1) with Student-t innovations, and GJR-GARCH(1,1,1) with a leverage term.
- Produces more than 2,600 genuinely out-of-sample one-day-ahead forecasts per model using expanding estimation windows with quarterly parameter refits, so every prediction uses only information available at the time.
- Evaluates forecasts the way the literature demands: QLIKE as the primary loss function (robust to noisy volatility proxies, per Patton 2011), MSE as secondary, Diebold-Mariano tests for statistical significance of model rankings, and Mincer-Zarnowitz regressions for calibration.
- Builds one-day 95% and 99% Value-at-Risk and backtests them rigorously with the Kupiec proportion-of-failures test and the Christoffersen independence and conditional coverage tests.
- Runs regime case studies on the 2018, 2020, and 2024-style volatility spikes to see how fast each model adapts when markets break.

Important disclosure: all quantitative results quoted below come from the project's clearly labeled synthetic demonstration mode, which generates artificial data from a known process so the machinery can be validated offline. They are not real market results; rerunning the same pipeline on S&P 500 or NIFTY 50 data takes one command.

Key finding from the validation run: the GARCH family beats naive volatility baselines by a statistically significant margin, but the real lesson sits in the tails. Every normal-innovation model produced too many 99% VaR exceedances, while the Student-t specification delivered coverage statistically indistinguishable from nominal. Distributional choice is a tail-risk decision, and backtests, not likelihood, should drive it.

Engineering details I am proud of:

- Every GARCH fit is constraint-checked (positivity, stationarity, nu > 2) at each of 41 quarterly refits; the pipeline halts rather than emit an impossible forecast.
- The script ships with a documented scipy-based maximum-likelihood fallback that matches the arch package to within 0.05% on log-likelihood, so it runs even without specialized econometrics libraries.
- A clearly labeled synthetic mode with a known data-generating process lets anyone validate the full machinery offline in under a minute, without ever confusing demonstration output with real market evidence.

The repository includes the full academic report, plain-English notes, and one-command reproducibility.

## Skills (comma-separated)

GARCH Modeling, Volatility Forecasting, Value-at-Risk, VaR Backtesting, Kupiec Test, Christoffersen Test, Diebold-Mariano Test, QLIKE Loss, Mincer-Zarnowitz Regression, Financial Econometrics, Risk Management, Time Series Analysis, Maximum Likelihood Estimation, Python, NumPy, Pandas, SciPy, Matplotlib, arch package, yfinance, Out-of-Sample Validation, Model Risk Management

## Media Recommendations

1. **Hero image:** the forecast comparison chart (outputs/02_forecast_comparison.png), showing all five volatility forecasts tracking realized absolute returns through calm periods and the 2020-style spike. It communicates the whole project in one glance.
2. **VaR backtest chart:** outputs/03_var_backtest_99.png, with exceedances marked as red dots against the VaR bound. Tail-risk storytelling at its clearest.
3. **Regime zoom panels:** the three regime case-study charts (outputs/regime_2020.png especially), showing how fast each model re-levels after a shock.
4. **Short screen recording (30 to 60 seconds):** running `python GARCH_Volatility_Forecasting_VaR_Backtesting.py --mode synthetic` and scrolling through the printed loss tables and backtest verdicts. Shows the pipeline is real and reproducible.
5. **PDF attachment:** the academic report (Word_Document_Content.md rendered to PDF) for recruiters who want depth.
