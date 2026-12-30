# Proposal: rebuilding Brownlees, Engle and Kelly (2011) in full

Paper: Brownlees, C., Engle, R. and Kelly, B. (2011), "A practical guide to volatility forecasting through calm and storm", Journal of Risk 14(2), 3-22. I work from the 23-page working-paper version and the authors' online appendix (22 pages), which holds the detailed tables the paper summarises.

## What the paper is about

Risk managers forecast volatility every day, mostly with GARCH-type models. The paper asks the practical questions that come before any model is put to work:

- Which of five GARCH models (GARCH, TARCH, EGARCH, APARCH, NGARCH) forecasts best, from one day to one month ahead?
- How much past data should the model be fitted on, how often should it be refitted, and does a Student t likelihood help?
- Did these models break down in the autumn of 2008, when S&P 500 volatility went above 100%?

Forecasts are made out of sample, 2001 to 2008, with a "base strategy": fit on every return since January 1990, refit once a week, Gaussian likelihood. They are scored with the QL loss, which ranks models correctly even when the true variance is replaced by a noisy proxy such as the squared return (Patton 2009). The S&P 500 is the main asset; panels of currencies, sector ETFs and country ETFs check that the results carry over. A long in-sample exercise on market returns since 1926, with a simulation, asks how unusual the 2008 losses were.

## Why I am rebuilding it

The October 2026 version in this repo was one notebook. It reproduced the five-model table (Table 2) closely and most of the crisis results, but it left out large parts of the paper:

- the estimation strategies (Student t, rolling windows, daily and monthly refits), which are the paper's main subject and its Table 2 labels;
- the Diebold-Mariano tests behind every significance claim;
- the 60-day historical variance baseline and the MSE loss of appendix Tables 6 and 7;
- the other four models on the asset panels (appendix Tables 8 and 10) and their winning frequencies;
- the option-pricing half of Section 3.5.

It also had no tests, its numbers were typed into the text by hand, and it said the paper's Section 3.5 percentages were inconsistent with the paper's own losses. Re-reading the paper, that was my mistake: the text quotes 0.247 for GARCH, but Table 2 prints 0.273, and 0.273 gives exactly the paper's 4.3% and 7.7%. The 0.247 is a typo in the paper.

## What I plan to do

1. Data. S&P 500 total-return and price indexes (Yahoo), ten dollar exchange rates (FRED H.10), nine sector SPDRs and 14 single-country iShares ETFs (Yahoo, dividend-adjusted), and Ken French's daily market return from 1926.
2. Check for volatility clustering before modelling: Ljung-Box on squared returns and Engle's ARCH-LM test (Tsay 2010, Section 3.3.1).
3. The walk-forward engine: for each model and estimation strategy, refit on the chosen window at the chosen frequency and forecast 1, 5, 10, 15 and 22 days ahead from every day's close.
4. Table 2 and appendix Table 6: five models plus two baselines (the paper's 60-day historical variance, and RiskMetrics EWMA as my addition), QL and MSE, Diebold-Mariano tests against GARCH.
5. Appendix Tables 1-5: the five strategy changes for each model, as percentage gains over the base strategy with Diebold-Mariano tests.
6. Table 3 and appendix Table 7: fall 2008.
7. Table 4 and appendix Tables 8 and 10: all five models on the three panels, with winning frequencies.
8. Section 3.5: the volatility, VaR and Black-Scholes error translation.
9. Tables 5 and 6: TARCH fitted on 1926-2008, in-sample losses, historical and simulated exceedance probabilities with 5,000 simulations.
10. Appendix Figure 1: the weekly TARCH parameter paths.
11. After the paper: the base strategy run unchanged from 2009 to the latest data, including the 2020 crash.

Pseudo code for the core step:

```
for each asset, model, strategy:
    for each refit date d (weekly, daily or monthly):
        fit model on returns in the window ending at d (expanding from 1990, or the last 4 or 8 years)
        for each trading day t from d until the next refit date:
            filter the variance up to t with the fitted parameters
            forecast h(t+k | t) for k in 1, 5, 10, 15, 22
score:  QL(r^2, h) = r^2/h - log(r^2/h) - 1   and   MSE = (r^2 - h)^2
        average over target days in the window; Diebold-Mariano test on loss differences
```

## Problems I expect

- The realized-variance proxy (the "rv" columns) needs NYSE-TAQ intraday quotes, which are not free. I replicate the squared-return half only and show the rv numbers for context.
- Datastream and Yahoo series differ day by day. QL is sensitive to quiet days, because it takes a log of the squared return, so a few thousandths of difference in average loss is expected.
- October found that my panel losses for the equity ETFs sit near 1.25, at the floor a perfect forecast reaches, against the paper's 2.2. I will re-run the diagnostics with all five models, but I don't expect to close that gap.
- The paper's 18 international ETFs include World, Emerging Markets and BRIC funds that did not exist in 1996, so they cannot be part of a balanced panel from that date. I use the 14 single-country funds that did.
- The appendix does not say which rolling-window label (medium or long) is the four-year window. I report both windows by length and compare signs and sizes, not labels.
- Daily refits of five models over eight years mean about 10,000 fits per model and strategy. I will run them in parallel and cache the forecasts.
- Tables 2, 3, 4, 5 and 6 and the zero-return handling were already run in October, so their tolerances are set after seeing results. I will say so in the pre-registration. The strategies, the baselines, MSE, the tests, the panel model comparison, the option translation and the parameter paths are new and registered blind.
