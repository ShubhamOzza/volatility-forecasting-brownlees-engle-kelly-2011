# Research log

I kept this log while working on the replication. Each entry matches one commit, so the commit history and this file tell the same story.

## 1. Starting point

The repo already held an October 2026 version: one notebook that ran the five GARCH models on the S&P 500 with the paper's base strategy, rebuilt Table 2 to within 0.007 on average, and covered the fall 2008 tables, the asset panels for TARCH, the 1926-2008 in-sample losses and the simulated exceedance probabilities. Its raw downloads and cached forecasts were committed in data/.

It left out most of what the paper is about. The estimation strategies (Student t, rolling windows, daily and monthly refits) were skipped for run time, there were no Diebold-Mariano tests, no historical-variance baseline, no MSE loss, and only TARCH on the panels. There were no tests, and every number in the text was typed by hand.

This time I had the paper and its online appendix side by side. The appendix holds what the paper only summarises: one strategy table per model, all five models with a 60-day historical variance in and after the crisis, and all five models on each panel with winning frequencies. I typed every number into paper/targets.json with its page and table. The appendix tables were read from page images, because the PDF text scrambles the significance stars.

Reading the two together turned up four things:

- The October notebook said the paper's Section 3.5 percentages (4.3% to 7.7%) don't follow from its losses. They do. The text quotes a GARCH loss of 0.247, but Table 2 prints 0.273, and with 0.273 the implied forecasts and both percentages come out exactly as printed. The 0.247 is a typo in the paper, and my October conclusion was wrong.
- Table 5's caption says the 1926-2008 TARCH has Student t errors; the text on p.18 says Gaussian. I will run both.
- The appendix winning frequencies come in steps of 1/8, 1/9 and 1/17, so the panels scored seem to hold 8 currencies, 9 sectors and 17 countries, against the 10, 9 and 18 in the text.
- The appendix calls the rolling windows "medium" and "long" without saying which is four years and which is eight.

The old notebook moved to notebooks/_october_version.ipynb so its numbers can be compared with the new code. data/ is no longer tracked: Yahoo, FRED and French files are downloaded by the code, and forecasts are cached locally by the run. The tutor notes and LinkedIn draft stay local.

## 2. Pre-registration

Before computing anything new I wrote every setting into config.yaml and committed it on its own: the data and the currency quoting convention, the out-of-sample and crisis windows, the five models and how each forecasts several days ahead, the six estimation strategies, the two baselines, the losses, the Diebold-Mariano test (one-sided, Bartlett kernel, lag set by the horizon and the sample length), the in-sample and simulation settings of Tables 5 and 6, the Section 3.5 translation, a tolerance for each table and 18 of the paper's claims.

Table 2, Table 3, the TARCH panels, Tables 5 and 6, the S&P 500 zero-return fix and the window dating had already been run in October, so the file marks their tolerances as set after seeing results. The October panel losses miss the paper by about 1, so I registered a panel tolerance that I expect to fail rather than loosen it. Everything else was registered blind.

One change from October is registered blind too: exchange rates are now all quoted as the dollar price of one unit of foreign currency. FRED quotes seven of the ten the other way, and for an asymmetric model the sign of a return matters, so mixed quoting would mix up what "bad news" means across the panel.

## 3. The package and its tests

The October notebook did everything in one place. I split it into a package, src/bek11, one module per job:

- data.py downloads and caches the S&P 500 indexes, the FRED exchange rates, the ETFs and French's daily market, and rebuilds the S&P days where the total-return index did not move.
- models.py fits the five models and makes their multi-step forecasts. GARCH, TARCH, EGARCH and APARCH come from the arch package. NGARCH is not in arch, so its likelihood (Gaussian and Student t) is written out with a numba-compiled variance filter.
- forecast.py is the walk-forward engine of Section 2.1 for any estimation strategy: expanding or rolling window, daily, weekly or monthly refits, Gaussian or Student t. It also makes the two baselines, the 60-day historical variance of the appendix and RiskMetrics EWMA.
- losses.py has QL and MSE, the origin and target dating of a window, and a one-sided Diebold-Mariano test with a Newey-West variance.
- insample.py does Tables 5 and 6, including a numba simulator for the 5,000 TARCH-t histories.
- economics.py is Section 3.5, and diagnostics.py the clustering tests and residual checks.
- jobs.py lists the 200 forecast runs and runs them in parallel; replicate.py and run_all.py build the tables, checks and claims.

The tests use synthetic data only to check the maths: QL's properties, the perfect-forecast floor against a simulation, the Diebold-Mariano test on a known gain, weekly refit days, that changing future returns does not change earlier forecasts, the GARCH multi-step formula against Tsay (2010) equation 3.17, the NGARCH recursion and fit, the historical variance, the window dating, the simulator's unconditional variance, and that the Section 3.5 formulas give the paper's 4.3% and 7.7% from Table 2's losses. A last test checks that every list in paper/targets.json is complete.

A first timing run showed the whole job is small: TARCH over eight years of weekly refits takes about five seconds, APARCH about thirty, and one simulated 82-year history half a second. The October one-day TARCH forecasts and the new ones agree to four decimals.

Code: src/bek11/*.py, tests/test_bek11.py.
