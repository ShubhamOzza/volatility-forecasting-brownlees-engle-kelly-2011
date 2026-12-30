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
