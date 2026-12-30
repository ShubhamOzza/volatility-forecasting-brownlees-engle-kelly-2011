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
