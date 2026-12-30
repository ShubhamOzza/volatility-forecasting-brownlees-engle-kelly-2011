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

## 4. The full run, and the optimiser

The full job is 200 walk-forward runs: the five models under six strategies on the S&P 500 (30), the base strategy from 2009 to the end of 2026 (5), and the base strategy on 33 currencies and ETFs (165), plus 5,000 simulated histories for Table 6.

The first run went wrong for EGARCH. Starting each weekly fit from last week's estimate, the optimiser walked off on a few series to a persistence of one and slopes in the millions, and the forecasts exploded into losses above 10^100. I added a guard: accept a warm-started fit only if it is stationary and at least as likely as last week's estimate on the same data, and otherwise refit from the package's default start. The rerun stopped on the euro, whose first APARCH fit on two years of data is a boundary estimate (beta = 1); that is still the maximum, so the guard now keeps it. A third run still had EGARCH exploding on the euro, Industrials and the S&P 500 4-year window: the optimiser was stuck at a fit far worse than a constant variance, and last week's estimate was just as bad, so the guard saw no problem. I added the constant-variance likelihood as a floor and reran everything.

Two more problems only showed when I checked the write-up against the tables. EGARCH on the 4-year window lost 30.3% at one day against the appendix's 2.3%. One week in December 2005 accounted for it: last week's estimate had a negative size coefficient, which in EGARCH feeds on itself (a small variance makes a large standardised return, which makes the variance smaller), and on the window shifted by one week its fitted variance collapsed to 4e-7 in January 2004. The default start gave nonsense too (a slope of -209), and that week's one-day forecasts reached 1e72. And NGARCH's fall 2008 one-day loss on currencies was 3.21 against the paper's 1.94. On the Canadian dollar an early fit had landed in a poor optimum (beta = 0 and a shift term of -14, close to a constant variance), about 150 log-likelihood points below the best fit, and every later warm start stayed there.

The final rule: every refit runs the optimiser twice, from last week's estimate and from textbook values scaled to the data, and keeps the more likely of the stationary estimates that beat a constant variance; the package default is tried only if neither is valid. The textbook start ends higher in 26% to 42% of refits, but almost always by rounding; it is better by more than one log-likelihood point in 0.5% of EGARCH refits and under 0.05% for the other models. The run now takes 18 minutes instead of 8. This is the one change after pre-registration.

I also added a spike check: each run's largest one-day forecast against the other models' on the same series. Only EGARCH on the Hong Kong dollar stands out, on a few days between 2002 and 2004. Every model spikes on the peg move, the won and the rupee in 2008, so those are the market.

Results: Table 2 within 0.007 on average (largest gap 0.028, EGARCH at one month) with the same one-day ranking; 15 of 17 checks pass, the failures being the panel loss levels (registered expecting to fail) and the simulated Table 6 probabilities (3.3 points against 3); 15 of 18 claims hold on my numbers and all 18 on the paper's; 4 of 5 hold from 2009 on.

Code: src/bek11/models.py (two starts), forecast.py, replicate.py, run_all.py, figures.py. Output: reports/results.json, figures/.

## 5. The write-up

The notebook, README, docs page and model card are written from results.json, with every number a token. Checking each sentence against the final tables changed several: the Hong Kong dollar's EGARCH spikes span 2002 to 2004, not only the 2003 peg move; some ETF losses sit below the normal perfect-forecast floor, which zero-return days and whole-cent prices explain, so "between the two floors" was wrong; a panel loss of 2.2 needs forecasts three times too low or six times too high, not "three to six"; and the bracketed paper numbers come from appendix Table 6, which differs from Table 2 only for GARCH at one day (1.462 against 1.460). The panel chart's floor labels overlapped and the strategy heatmap's column names ran together; both were redrawn.

Files: notebooks/BEK_2011_Replication.ipynb, README.md, MODEL_CARD.md, docs/, tools/.

## 6. Portfolio card

The card text comes from tokens and its thumbnail is drawn from the yearly one-day losses of GARCH and TARCH, so it carries no typed number.

Files: tools/make_card.py, reports/card.json.
