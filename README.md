# Project I-6: Volatility Forecasting with the GARCH Family and VaR Backtesting

A complete, reproducible risk econometrics pipeline: stylized facts, four volatility models, expanding-window out-of-sample forecasts with quarterly refits, QLIKE/MSE evaluation with Diebold-Mariano and Mincer-Zarnowitz tests, residual diagnostics, Kupiec and Christoffersen VaR backtests, and regime case studies for 2018, 2020, and 2024-style volatility spikes.

## Quick start

```bash
pip install -r requirements.txt

# Offline demonstration on a labeled synthetic series (no internet needed):
python GARCH_Volatility_Forecasting_VaR_Backtesting.py --mode synthetic

# Real data, S&P 500 (default) or NIFTY 50:
python GARCH_Volatility_Forecasting_VaR_Backtesting.py --mode yfinance --ticker ^GSPC
python GARCH_Volatility_Forecasting_VaR_Backtesting.py --mode yfinance --ticker ^NSEI

# Your own data:
python GARCH_Volatility_Forecasting_VaR_Backtesting.py --mode csv --csv my_data.csv
```

The synthetic demo finishes in well under a minute with the `arch` package installed. Without `arch`, a documented internal maximum-likelihood estimator is used automatically (identical methodology, a few minutes of runtime, estimates validated to match `arch` within 0.05% on log-likelihood). Add `--force-fallback` to exercise the internal estimator explicitly.

## File map

| File | Purpose |
|---|---|
| `GARCH_Volatility_Forecasting_VaR_Backtesting.py` | The entire pipeline: data loading, models, forecasting, evaluation, VaR backtests, plots, CSV exports |
| `Word_Document_Content.md` | Full academic report content (title, abstract, methodology, interpretation, validation, limitations, conclusion) |
| `LinkedIn_Project_Portfolio_Entry.md` | Portfolio entry: title, description, skills, media recommendations |
| `Plain_English_Project_Notes.md` | Plain-language explanation plus interview-ready summary |
| `README.md` | This file |
| `requirements.txt` | Python dependencies |
| `outputs/` | All generated artifacts (created on first run) |

### Files written to `outputs/` by a run

| Artifact | Content |
|---|---|
| `stylized_facts.csv` / `01_stylized_facts.png` | Summary statistics, normality and ARCH tests, ACF panels |
| `residual_diagnostics.csv` | Ljung-Box and ARCH-LM tests on standardized residuals of each model |
| `parameter_significance.csv` | Full-sample parameter estimates with Wald p-values, including the GJR-GARCH leverage (gamma) significance test |
| `refit_parameter_history.csv` | Estimated parameters at every quarterly refit, with constraint checks |
| `daily_forecasts.csv` | Realized returns and every model's one-day-ahead variance forecast |
| `loss_table.csv` | QLIKE (primary) and MSE (secondary) per model |
| `diebold_mariano.csv` | Pairwise DM tests on QLIKE loss |
| `mincer_zarnowitz.csv` | Calibration regressions per model |
| `var_backtests.csv` | Kupiec and Christoffersen results at 95% and 99% VaR |
| `02_forecast_comparison.png` | All forecasts vs realized absolute returns, 2015 to 2025 |
| `03_var_backtest_95.png`, `03_var_backtest_99.png` | VaR bounds with exceedances marked |
| `regime_2018.png`, `regime_2020.png`, `regime_2024-style.png` | Stress-window zoom charts |
| `regime_case_studies.csv` | Peak vols and 99% VaR breaches per regime |

## Data schema (CSV mode)

The CSV needs a date column and either prices or returns. Column names are case-insensitive.

| Column role | Accepted names | Notes |
|---|---|---|
| Date | `date`, `datetime`, `timestamp`, `time` | Any format parseable by pandas |
| Price (option A) | `price`, `close`, `adj_close`, `adjclose` | Log returns are computed internally |
| Return (option B) | `return`, `returns`, `log_return`, `ret` | Decimal or percent both accepted (auto-detected) |

Example:

```
date,close
2010-01-04,1132.99
2010-01-05,1136.52
...
```

## Dependencies

Required: `numpy`, `pandas`, `scipy`, `matplotlib`.
Optional: `arch` (preferred GARCH estimator; a validated internal fallback is used if absent), `yfinance` (only for `--mode yfinance`).

## Methodological notes and honesty rules

- Forecasts are genuinely out of sample: expanding estimation window, quarterly refits, one-day-ahead propagation between refits.
- QLIKE is the primary loss because it remains consistent for the true model even when scored against the noisy squared-return proxy (Patton, 2011); MSE is reported as secondary.
- Every GARCH fit is constraint-checked (omega > 0, alpha and beta nonnegative, alpha + beta < 1, alpha + gamma/2 + beta < 1 for GJR, nu > 2); the pipeline halts rather than emit an impossible forecast.
- Two naive baselines are used: a 250-day rolling historical variance and a fast-moving 21-day rolling historical variance. Every GARCH variant is checked against both on QLIKE, and the check is printed and enforced, not just claimed.
- The GJR-GARCH leverage term (gamma) is tested for statistical significance (Wald p-value from the arch package's covariance matrix) on the full sample, not just reported as a point estimate.
- Synthetic demo mode exists to validate the machinery on a known data-generating process. Demo output is labeled as such everywhere and must never be presented as real market evidence.
- Expected Shortfall is deliberately not reported: without joint VaR-ES scoring functions, a standalone ES figure would risk inconsistency rather than add insight.
- VaR backtest verdicts are reported honestly: models that fail Kupiec or Christoffersen tests are marked REVIEW, not hidden.
