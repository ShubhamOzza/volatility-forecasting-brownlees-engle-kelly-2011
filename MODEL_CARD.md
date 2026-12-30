# Model card: GARCH volatility forecasts, Brownlees, Engle and Kelly (2011)

This card describes the forecasting method in this repository, what it was tested on, and where it should not be trusted. The numbers behind each statement are in `README.md` and the notebook.

## What it is

Five univariate GARCH-family models of daily return variance: GARCH(1,1), the threshold model TARCH (GJR), EGARCH, APARCH and NGARCH. Each is fitted by maximum likelihood with a zero mean, refitted every week on all data since the start of the sample, and used to forecast the variance of each of the next 1 to 22 trading days. Forecasts are analytic for GARCH, TARCH and NGARCH and simulated (1,000 seeded paths) for EGARCH and APARCH. The appendix's variations are included: rolling 4- and 8-year windows, daily and monthly refits, and Student t errors. Two simple baselines, a 60-day historical variance and an exponentially weighted average with decay 0.94, are scored on the same days.

## Intended use

- Teaching and research: comparing volatility models out of sample with the QL and MSE losses and Diebold-Mariano tests.
- Risk inputs: one-day to one-month variance forecasts for VaR or option pricing, as in the paper's Section 3.5.
- A baseline for newer volatility models (realized-volatility models, machine-learning forecasts).

## Out of scope

- Forecasting returns. The models forecast variance only; the mean is set to zero.
- Long-horizon forecasts in a crisis without judgement. One-month forecasts were too low for months in fall 2008 and in spring 2020.
- Pegged or managed currencies. The Hong Kong dollar's EGARCH forecasts explode after the 2003 peg change.
- Intraday risk. Only daily close-to-close returns are used.

## Data

S&P 500 total return index and sector and country ETFs from Yahoo Finance, exchange rates from FRED, and the daily US market since 1926 from Ken French's data library. No synthetic data is used for any result; simulated paths appear only in the paper's Table 6 test and in unit tests of the formulas.

## Evaluation

Out-of-sample QL and MSE losses for 2001 to 2008 compared with the paper's Tables 2 to 4 and appendix Tables 1 to 10, one-sided Diebold-Mariano tests against GARCH, the in-sample tests of Tables 5 and 6 on 1926 to 2008, and eighteen of the paper's claims scored on the paper's numbers, on mine, and on 2009 to the present. The settings, tolerances and claims were committed in `config.yaml` before the full run.

## Limitations

- The squared return is a noisy proxy for the true variance; the paper's realized-variance results are not reproduced.
- The panel loss levels are well below the paper's, for reasons I could not find; the model rankings match.
- Each weekly fit starts from last week's estimate and from textbook values and keeps the more likely result. Even so, the likelihoods of EGARCH and NGARCH have several local optima, and an estimate can still be a poor one in a week the README does not flag.
- Yahoo data are not Datastream: days on which the total return index did not move were rebuilt from the price index, and in the scoring window dropping them changes TARCH's one-day S&P loss by more than its whole gap to the paper.
