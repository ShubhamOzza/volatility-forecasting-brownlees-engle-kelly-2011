# Plain English Project Notes

## What we made

A complete, runnable research pipeline that answers a practical question: how good are the standard models at predicting tomorrow's stock market volatility, and can we trust the risk numbers (Value-at-Risk) built on top of them?

The project takes fifteen years of daily index returns, trains four well-known volatility models, generates honest one-day-ahead forecasts for a full decade, scores those forecasts with the right statistical tests, and then checks whether the VaR limits the models produce are breached as often as they should be, no more and no less.

Everything runs from one Python script. It works on real market data (downloaded automatically or read from a CSV), and it also has a built-in synthetic demo mode that creates artificial market data with known properties, so anyone can verify the whole pipeline offline in seconds. Demo results are always labeled as demonstration, never as real market evidence.

## The concept, in plain terms

Market volatility is not constant. Calm periods cluster together and crises cluster together. That simple observation is the whole reason GARCH models exist: they let today's volatility forecast depend on yesterday's volatility and yesterday's surprise.

Think of it like forecasting the weather's storminess. A naive forecaster says "the average storminess over the last year is my forecast" (that is our historical baseline). A better forecaster says "yesterday was stormy, so today is probably stormy too, but I slowly forget" (that is EWMA, the RiskMetrics approach). The best forecasters also say "bad news makes me more nervous than good news" (that is the GJR leverage model) and "I know storms can be much wilder than a bell curve suggests" (that is the Student-t model).

Once you have a volatility forecast, Value-at-Risk follows directly: if tomorrow's volatility is 1% and returns follow a given distribution, then "we should not lose more than X% on 99 out of 100 days." The backtesting part of the project simply counts how often that promise was broken and asks whether the breakage rate is statistically acceptable.

## How we made it, step by step

1. **Data.** Fifteen years of daily log returns, 2010 to 2025, from the S&P 500 or NIFTY 50 via yfinance, from a user CSV, or from the labeled synthetic generator.
2. **Stylized facts.** We first prove the data actually has the features GARCH is designed for: volatility clustering, fat tails, and ARCH effects.
3. **Models.** EWMA with the RiskMetrics decay of 0.94, GARCH(1,1) with normal and with Student-t innovations, and GJR-GARCH which reacts more to losses than gains. Two rolling historical-volatility baselines (a slow 250-day window and a fast 21-day window) are kept as honesty anchors alongside EWMA.
4. **Honest forecasting.** Starting in 2015, we refit the models every quarter using only past data (an expanding window), then forecast one day ahead at a time. No future information ever leaks into a forecast.
5. **Scoring.** Forecasts are scored with QLIKE (the academically preferred loss) and MSE. Diebold-Mariano tests check whether one model's edge is statistically real or just luck. Mincer-Zarnowitz regressions check whether forecasts are properly scaled.
6. **Diagnostics.** We test the leftover residuals to confirm each model actually captured the volatility patterns instead of leaving structure behind.
7. **VaR backtesting.** We compute 95% and 99% VaR every day for ten years and apply the standard regulatory tests (Kupiec and Christoffersen) to see whether exceedances happen at the right rate and without clustering.
8. **Stress case studies.** We zoom into the 2018, 2020, and 2024-style volatility spikes to see which models react fast enough when it matters most.

## What we found (validation run on the labeled synthetic data)

- All GARCH variants beat both naive historical-volatility baselines (the 250-day and the 21-day rolling windows) by a large, statistically significant margin.
- The leverage model (GJR-GARCH) ranked first, because the demonstration data, like real equity markets, reacts more to bad news.
- At the 95% VaR level most models did fine, but not all: the Student-t model was marginally too tight (6.0% exceedances against a 5% promise, Kupiec p = 0.021) and is honestly flagged as a borderline failure. At the 99% level, every model that assumed normally distributed shocks broke its promise too often; only the Student-t model kept it. The lesson: for deep-tail risk, the shape of the distribution matters more than the volatility formula, and a model can be the best choice in the extreme tail while still being marginal at milder levels.
- In crisis windows the recursive models re-leveled within days, while the slow historical baseline lagged for months and collected the most VaR breaches.

## Interview-ready explanation

If an interviewer asks "walk me through this project," here is a sixty-second version:

"I built a volatility forecasting and VaR backtesting pipeline on fifteen years of daily index returns. The core design choice was honesty: expanding estimation windows with quarterly refits, so all 2,600 forecasts per model are genuinely out of sample, and every forecast uses only information available at the time. I compared EWMA RiskMetrics, GARCH with normal and Student-t innovations, and GJR-GARCH for the leverage effect, against naive baselines. I scored forecasts with QLIKE because Patton showed it is robust to noisy volatility proxies, and I used Diebold-Mariano tests to confirm which differences were significant rather than eyeballing a table. The most interesting result was in the tails: normal-innovation models failed the Kupiec test at 99% VaR while the Student-t model passed cleanly, which tells you distributional assumptions are a risk decision, not a cosmetic one. I also validated the engineering: constraint checks at every refit, a scipy fallback estimator that matches the arch package to within 0.05% on likelihood, and a labeled synthetic mode with a known data-generating process so the machinery can be verified offline without ever mistaking a demo for market evidence."

Likely follow-up questions and short answers:

- **Why QLIKE instead of MSE?** True volatility is unobservable, so we score against a noisy proxy. QLIKE still ranks the true model first asymptotically with such a proxy; MSE does not have that guarantee.
- **Why quarterly refits instead of daily?** It balances adaptation against estimation noise. Between refits the variance recursion still reacts to shocks daily, so crises are picked up through the data channel even with stale parameters.
- **Why is EWMA still competitive?** It is nearly parameter-free, so it has almost no estimation error. Beating it significantly requires getting the asymmetry right, which is what GJR adds.
- **What would you add next?** Realized-volatility proxies from intraday data, Expected Shortfall with joint VaR-ES backtests, and a multivariate extension like DCC for portfolio-level risk.
