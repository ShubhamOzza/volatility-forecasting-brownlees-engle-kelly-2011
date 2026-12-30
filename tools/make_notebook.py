"""Write notebooks/BEK_2011_Replication.ipynb (executed afterwards with nbconvert).

Every table is computed live in the notebook from the downloaded data and the cached forecasts that
`python -m bek11.run_all` writes to data/forecasts (200 walk-forward runs and 5,000 simulations take about ten
minutes, so the notebook reads them rather than redoing them). Numbers in the prose are {{tokens}} filled from
results.json, paper/targets.json and config.yaml by tools/render.py, so no result is typed by hand.

    python tools/make_notebook.py           write the notebook
    python tools/make_notebook.py --check   exit 1 if the notebook's text is out of date (used by the tests)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

OUT = ROOT / "notebooks" / "BEK_2011_Replication.ipynb"

CELLS = [
("md", """# Did GARCH volatility forecasts break down in the 2008 crisis? A replication of Brownlees, Engle & Kelly (2011)

Replication of Brownlees, C., Engle, R. and Kelly, B. (2011), "A practical guide to volatility forecasting through
calm and storm", Journal of Risk 14(2), 3-22, with its online appendix. Built for my portfolio of paper replications.

Short version. The paper forecasts daily volatility with five GARCH models, from one day to one month ahead, refits
them every week as a risk desk would, and asks which model and which estimation choices work best, and whether the
models failed in the autumn of 2008. I rebuilt the whole forecasting exercise from free data: the five models on the
S&P 500 under six estimation strategies, a 60-day historical variance baseline, Diebold-Mariano tests, three panels
of currencies and ETFs, the 80-year in-sample test with {{results.in_sample.n_simulations:,}} simulations, and the paper's translation of losses
into VaR and option-price errors. Then I ran the same code on {{results.prose.ext_years}} more years, to
{{results.extension.end}}.

Main results. The paper's main table comes back to within {{results.checks.table2_ql_mean_abs.value:.3f}} on
average, with the same one-day ranking (TARCH first, GARCH last). The estimation-strategy results match in sign in
{{results.checks.strategy_window_sign_agreement.value:.0%}} of the rolling-window cells, and the crisis finding
holds: one-day losses in fall 2008 were {{results.prose.tarch_fall_ratio_1d:.2f}} times the 2001-2008 level, one-month
losses {{results.prose.tarch_fall_ratio_1m:.2f}} times. {{results.prose.claims_mine_n}} of the
{{results.prose.claims_n}} claims I registered hold on my numbers. Two things do not replicate: the loss levels of
the asset panels, which the paper puts about {{results.prose.panel_gap_sectors_1d:.1f}} above anything a sensible
forecast can score, and the simulated probabilities at short horizons. I also found that a "{{config.economics.losses_to_translate.quoted.GARCH}}" in the paper's
Section 3.5 is a typo for Table 2's {{config.economics.losses_to_translate.table2.GARCH}}, which my October version missed. Section 16 below goes through all of it."""),

("md", """## 0. Setup

The package `bek11` holds the code, one module per stage. `config.yaml` holds every setting (committed before the
full run), `paper/targets.json` every number I copied from the paper and its appendix with page and table, and
`reports/results.json` everything the full run produced. The cell below loads all three, the downloaded data and the
cached forecasts. If data/ is empty, run `python -m bek11.run_all` from the project root first."""),

("code", """import json, sys, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd
from IPython.display import Image, display

from bek11 import data, diagnostics, forecast, insample, losses, replicate as R
from bek11.config import load_config, load_targets
from bek11.jobs import slug

cfg, T = load_config(), load_targets()
RES = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
H, LAB, MODELS = cfg["forecast"]["horizons"], cfg["forecast"]["labels"], cfg["forecast"]["models"]
OOS, CRISIS = cfg["periods"]["out_of_sample"], cfg["periods"]["crisis"]
pd.set_option("display.precision", 3)

def frame(d, index=LAB):
    return pd.DataFrame(d, index=index).T

def table(name):
    t = RES["tables"][name]
    return pd.DataFrame(t["rows"])[t["columns"]]

def fig(key):
    display(Image(filename=str(ROOT / RES["figures"][key])))"""),

("md", """## 1. The paper in one page

The problem. Risk managers forecast volatility every day, and most of them use a GARCH-type model. A forecast cannot
be checked against the true volatility, because nobody observes it. Before 2008 the practical questions had no
settled answers: which GARCH model, how much history to fit it on, how often to refit, and whether a fat-tailed
likelihood helps. Then, in the fall of 2008, S&P 500 realized volatility went above 100% (the paper's Figure 1), and
practitioners and academics started asking whether the standard models still worked.

The idea. Treat forecasting as a real-time exercise and score it with a loss function that ranks models correctly
even when the truth is replaced by a noisy proxy. Patton (2009) shows that the QL loss has that property, and that
it does not grow with the level of volatility, so a loss in a crisis can be compared with a loss in calm times.

The test, step by step:

1. Five models: GARCH, TARCH, EGARCH, APARCH and NGARCH (Section 2.2).
2. Base strategy: fit on all returns since January 1990 by Gaussian maximum likelihood, refit every week, and every
   day forecast the variance 1, 5, 10, 15 and 22 trading days ahead (Section 2.1).
3. Score the forecasts from 2001 to 2008 with QL against the squared return and against realized variance
   (Section 2.3, Table 2). Change one choice at a time: Student t, 4- or 8-year rolling windows, daily or monthly
   refits, and test each change with Diebold-Mariano (Table 2 labels, appendix Tables 1-5).
4. Compare the models in fall 2008 (Table 3, appendix Table 7) and on panels of currencies, sector ETFs and country
   ETFs (Table 4, appendix Tables 8 and 10).
5. Translate a loss difference into VaR and option-price errors (Section 3.5).
6. Fit TARCH on market returns from 1926 to 2008 and ask how often losses as large as fall 2008's happened before,
   and how often they happen in simulated TARCH worlds (Section 4, Tables 5 and 6).

```
for each model and estimation strategy:
    for each week w from 2001 to 2008:
        fit the model on returns in the window ending at the close of w
        for each day t in the next week:
            h(t+k | t) for k = 1, 5, 10, 15, 22
score:  QL(r^2, h) = r^2/h - log(r^2/h) - 1, averaged over target days
test:   Diebold-Mariano on the daily loss differences, one-sided
```

The headline numbers. TARCH has the lowest one-day loss on the S&P 500, {{targets.table2.r2.TARCH.0}} against
GARCH's {{targets.table2.r2.GARCH.0:.3f}} (Table 2). In fall 2008 TARCH's one-day loss is {{targets.table3.fall_r2.0}},
barely above the full sample's {{targets.table3.full_r2.0}}, while its one-month loss is {{targets.table3.fall_r2.4}}
against {{targets.table3.full_r2.4}} (Table 3). Losses that large at one month happened in
{{targets.table6.historical.4}}% of four-month windows since 1926 (Table 6). The paper's conclusion: the crisis was
an ordinary season for one-day forecasts and a rare, but not impossible, one for one-month forecasts.

| | Paper | This replication |
|---|---|---|
| S&P 500 returns | Datastream, dividend-adjusted, 1990-2008 | Yahoo's S&P 500 total return index, {{results.data.series.S&P 500 total return.first}} to {{results.data.series.S&P 500 total return.last}} |
| Volatility proxy | squared return and realized variance from TAQ | squared return only (TAQ is not free) |
| Currencies | ten against the dollar (Table 1); the appendix's winning frequencies point to eight | the same ten from FRED H.10 |
| Sector ETFs | nine SPDRs | the same nine (Yahoo, adjusted closes) |
| Country ETFs | 18 in the text, 17 named in Table 1 | the 14 single-country iShares funds that existed in March 1996 |
| Market since 1926 | daily market returns | CRSP value-weighted market from Ken French's library ({{results.meta.french_vintage}}) |
| Simulations | {{targets.table6.n_simulations:,}} | {{results.in_sample.n_simulations:,}} |
| Extra | | 60-day historical variance and RiskMetrics EWMA as baselines, MSE, Diebold-Mariano tables, 2009-{{results.prose.ext_end_year}} |"""),

("md", """## 2. Data

Four sources, all free. The S&P 500 total return index reinvests dividends, like the paper's Datastream series;
returns are 100 times log differences, so they are in percent. Exchange rates are FRED's noon buying rates, all
turned into the dollar price of one unit of foreign currency, so that a negative return means the dollar rose. The
ETFs use Yahoo's adjusted closes, and each panel starts on the date in the paper's Table 1. The cell prints the
coverage of every series and five random S&P 500 days."""),

("code", """sp, fixed = data.sp500(cfg)
pans = data.panels(cfg)
mkt, vintage = data.market_1926(cfg)
display(table("data"))
sp.sample(5, random_state=0).to_frame("S&P 500 log return (%)")"""),

("md", """Every series covers the paper's window. The S&P 500 runs from {{results.data.series.S&P 500 total return.first}}
to {{results.data.series.S&P 500 total return.last}}, {{results.data.series.S&P 500 total return.n:,}} trading days,
so the same code can forecast {{results.prose.ext_years}} years past the paper.

One thing in the data needs fixing before any loss is computed. QL takes the log of the squared return, so a day
with a return of exactly zero scores an infinite loss. The total return index has a few days on which it did not
move while the price index did: stale prints, not flat markets. I rebuild each as the price index's return plus that
month's average daily dividend accrual."""),

("code", """table("zero_days")"""),

("md", """Two of the four days fall inside the 2001-2008 scoring window. On 29 August 2002 the rebuilt return is almost
exactly zero, because the price move and the dividend accrual cancel, and QL punishes a near-zero squared return
hard. Section 6 below shows how much that one day moves the main table. The panels have many more zero-return days
(currency quotes that did not change, thin early ETF trading); those days are dropped from scoring and counted in
section 9."""),

("md", """### Is there volatility clustering to forecast? (Tsay 2010, Section 3.3.1)

Before fitting any GARCH model it is worth checking that there is something for it to find. Two standard tests on
the returns the first forecast is fitted on (1990-2000): Ljung-Box on squared returns (McLeod and Li 1983) and
Engle's (1982) ARCH-LM test, which regresses squared returns on their own lags. Ljung-Box on the returns themselves
checks the zero-mean assumption."""),

("code", """dg = cfg["diagnostics"]
pd.Series(diagnostics.clustering(sp.loc[dg["residual_fit"]["start"]:dg["residual_fit"]["end"]], dg["ljung_box_lags"], dg["arch_lm_lags"]))"""),

("md", """The clustering is overwhelming. Ljung-Box on squared returns at 10 lags is
{{results.diagnostics.clustering_1990_2000.lb_r2.10.Q:.0f}} and the ARCH-LM statistic is
{{results.diagnostics.clustering_1990_2000.arch_lm.LM:.0f}}, both with p-values that print as zero. The returns
themselves are close to uncorrelated (first-order autocorrelation
{{results.diagnostics.clustering_1990_2000.acf_r_1:.3f}}), so a zero mean, as in the paper's equation (1), is a fair
simplification. Excess kurtosis is {{results.diagnostics.clustering_1990_2000.excess_kurtosis:.1f}}: fat tails, part
of which a GARCH model explains by changing variance."""),

("md", """## 3. Design choices

| Choice | What I did | Why |
|---|---|---|
| Forecast origins | from the close before 2 January 2001 to the close before 31 December 2008 | every target day in the window has a one-day forecast |
| Refit day | the last trading day of each week, on data through that close | the paper's weekly base strategy; nothing after the close is used |
| Optimiser start | last week's estimate and textbook values; the more likely fit is kept | warm starts alone got stuck in poor optima (section 5 below) |
| Multi-step forecasts | closed form for GARCH, TARCH, NGARCH; mean of {{config.forecast.simulation_paths:,}} simulated paths for EGARCH and APARCH | EGARCH and APARCH have no closed form |
| Rolling windows | 4 and 8 calendar years | Section 2.1; the appendix does not say which of its "medium" and "long" labels is which |
| Window dating | a forecast counts in a sub-window when it was made inside it and targets a day inside it; target dating shown next to it | the paper does not say; section 8 below shows both |
| Zero returns | S&P days rebuilt; panel and 1926 days dropped from scoring and counted | QL is infinite at a zero return |
| Currency quotes | dollars per unit of foreign currency for all ten | an asymmetric model needs one meaning of "bad news" across the panel |
| Diebold-Mariano | one-sided, Newey-West variance with lag (h-1) + 4(T/100)^(2/9) | the appendix's null of "equal or inferior predictive ability"; h-day forecasts overlap |
| Baselines | 60-day historical variance (the appendix's HIS) and RiskMetrics EWMA, lambda {{config.baselines.EWMA.lambda}} | HIS is the paper's own baseline; EWMA is what many desks run |
| Table 5 errors | Student t as primary, Gaussian alongside | the caption says t, the text says Gaussian |
| Seeds | {{config.forecast.seed}} for simulated forecasts, {{config.in_sample.seed}} for Table 6 | rerunnable to the same numbers |"""),

("md", """## 4. How forecasts are scored (Section 2.3)

The QL loss compares a variance forecast h with the squared return r^2:

QL = r^2/h - log(r^2/h) - 1.

It is zero when the two agree and depends only on their ratio, so a day in 2008 and a calm day in 2005 count the
same. One consequence matters for reading every table below. Even a perfect forecast does not score zero, because
r^2 is a noisy draw around the true variance. With normal returns, r^2/h is a chi-squared(1) draw and the expected
loss is {{results.prose.floor_normal:.2f}}. That is the floor. The cell computes it exactly and by simulation, and for fat-tailed Student t returns
with the degrees of freedom estimated on the 1926-2008 market."""),

("code", """z2 = np.random.default_rng(0).standard_normal(2_000_000) ** 2
nu = RES["in_sample"]["t"]["params"]["nu"]
pd.Series({"floor, normal returns (exact)": losses.perfect_forecast_floor_normal(),
           "floor, normal returns (simulated)": losses.ql(z2, 1.0).mean(),
           f"floor, Student t({nu:.1f}) returns (exact)": losses.perfect_forecast_floor_t(nu)})"""),

("md", """A perfect forecast scores {{results.prose.floor_normal:.3f}} with normal returns and
{{results.prose.floor_t:.3f}} with t returns of {{results.in_sample.t.params.nu:.1f}} degrees of freedom. So the
paper's S&P 500 losses, from {{targets.table2.r2.TARCH.0}} to {{targets.table2.r2.EGARCH.4}}, are only a little above what perfect knowledge would score. This floor
comes back in section 9, where it decides which of two sets of panel numbers can be right."""),

("md", """## 5. The five models and how they are refitted (Section 2.2)

| Model | Variance equation | What it adds |
|---|---|---|
| GARCH | h(t+1) = w + a r(t)^2 + b h(t) | volatility clustering |
| TARCH | h(t+1) = w + (a + g 1[r(t)<0]) r(t)^2 + b h(t) | falls raise volatility more than rises |
| EGARCH | log h(t+1) = w + a(abs z(t) - E abs z) + g z(t) + b log h(t) | asymmetry, and the variance cannot go negative |
| APARCH | h(t+1)^(d/2) = w + a(abs r(t) - g r(t))^d + b h(t)^(d/2) | estimates the power d as well |
| NGARCH | h(t+1) = w + a (r(t) + g)^2 + b h(t) | asymmetry by shifting the news term |

GARCH, TARCH, EGARCH and APARCH come from the arch package; NGARCH is not in it, so I wrote its likelihood with a
compiled variance filter. Multi-step GARCH forecasts follow Tsay's equation 3.17: h(k+1) = w + (a+b) h(k), and the
same with a + g/2 + b for TARCH.

One change I had to make after the first full runs. I had planned to start each weekly fit from last week's
estimate only, as a desk would. That fails in two ways. On a few series EGARCH's optimiser walked off to nonsense
(slopes in the hundreds, a likelihood far below a constant variance) and its forecasts exploded. And NGARCH on
exchange rates got stuck: an early fit landed in a poor local optimum (no persistence, a huge shift term, close to a
constant variance), and every later fit started from there and stayed. So each refit now runs the optimiser from two
starting points, last week's estimate and textbook values scaled to the data (persistence near 0.98, mild asymmetry),
and keeps the more likely of the stationary estimates that beat a constant variance. The cell counts how often the
textbook start won, by model, across all 200 runs."""),

("code", """pd.DataFrame(RES["fits"]).T.rename(columns={"cold_starts": "textbook start kept",
                                          "material": "better by over 1 log-lik point"})"""),

("md", """The textbook start ends higher in a large share of refits, from {{results.fits.NGARCH.share:.0%}} for
NGARCH to {{results.fits.TARCH.share:.0%}} for TARCH, but almost always by a rounding margin: both starts reach the
same optimum and the optimiser stops a hair apart. The column that matters is the share in which it was better by
more than one log-likelihood point: {{results.fits.EGARCH.material_share:.2%}} of EGARCH refits,
{{results.fits.NGARCH.material_share:.2%}} for NGARCH, {{results.fits.APARCH.material_share:.2%}} for APARCH,
{{results.fits.TARCH.material_share:.2%}} for TARCH and {{results.fits.GARCH.material_share:.2%}} for GARCH. Those
are the weeks in which last week's estimate would have left the model in a worse optimum. I list the change under changes
after pre-registration in section 16.

Before trusting the model, a check on its assumptions: fit TARCH on 1990-2000 and test the standardised residuals
z = r / sqrt(h). If TARCH captures the clustering, the squared residuals should be uncorrelated."""),

("code", """pd.Series(diagnostics.residual_check(sp.loc[dg["residual_fit"]["start"]:dg["residual_fit"]["end"]], dg["ljung_box_lags"]))"""),

("md", """It does. Ljung-Box on the squared residuals at 10 lags has a p-value of
{{results.diagnostics.tarch_residuals_1990_2000.lb_z2.10.p:.2f}}, against an essentially zero p-value for the raw
squared returns. Persistence (a + g/2 + b) is {{results.diagnostics.tarch_residuals_1990_2000.persistence:.3f}}, and
the asymmetry term g ({{results.diagnostics.tarch_residuals_1990_2000.params.gamma[1]:.3f}}) is much larger than a
({{results.diagnostics.tarch_residuals_1990_2000.params.alpha[1]:.3f}}): almost all of the reaction to news comes
from down days. The residuals still have excess kurtosis of
{{results.diagnostics.tarch_residuals_1990_2000.z_excess_kurtosis:.1f}}, which is why the paper also tries a Student t
likelihood (section 7)."""),

("md", """## 6. Which model forecasts best? (Table 2 and appendix Table 6)

The main comparison: average QL loss of each model at each horizon over 2001-2008, base strategy. I add the
appendix's 60-day historical variance (HIS) and RiskMetrics EWMA as baselines, and run the appendix's one-sided
Diebold-Mariano test of each model against GARCH (stars: 10%, 5%, 1%). The cell recomputes everything from the
cached forecasts and prints my losses minus Table 2's, then the full table with the paper's numbers in brackets. The
brackets come from appendix Table 6, which prints the same losses with the test stars; the two tables agree except for
GARCH at one day, {{targets.appendix_table6.ql_r2.GARCH.0:.3f}} in the appendix and {{targets.table2.r2.GARCH.0:.3f}} in
Table 2."""),

("code", """sp_live, fc_sp, series_sp = R.sp500_tables(cfg, sp, RES["data"]["sp500_zero_days_oos"])
mine = frame(sp_live["full"]["QL"])
display((mine.loc[MODELS] - frame(T["table2"]["r2"])).round(3))
table("table2")"""),

("code", """fig("fig2")"""),

("md", """This is a close match. Across the 25 cells my losses are within
{{results.checks.table2_ql_mean_abs.value:.3f}} of the paper's on average, the largest gap is
{{results.checks.table2_ql_max_abs.value:.3f}} (EGARCH at one month), and mine are slightly lower in all but
{{results.prose.table2_n_above}} cells (mean gap {{results.prose.table2_mean_gap:+.3f}}). The one-day ranking is the
paper's exactly: {{results.checks.table2_rank_1d_identical.value}}.

The pattern is the paper's main result:

- The asymmetric models win at short horizons. At one day TARCH's loss is
  {{results.prose.tarch_garch_1d_gap:.3f}} below GARCH's (paper {{results.prose.paper_tarch_garch_1d_gap:.3f}}), and
  all four asymmetric models beat GARCH at the 1% level, as in the appendix.
- The edge narrows with the horizon. By one month the five models are within {{results.prose.spread_1m:.3f}} of each
  other. My TARCH is still significant at 10% there (p = {{results.sp500.dm.TARCH.QL.p.4:.2f}}) where the paper's is
  not, a borderline difference.
- Every GARCH model beats the historical variance at every horizon, and at one day by
  {{results.prose.his_minus_garch_1d:.3f}} for GARCH. HIS comes within
  {{results.checks.appx6_his_ql_mean_abs.value:.3f}} of the paper's HIS on average. EWMA, with no estimated parameters,
  sits between GARCH and HIS.

Why mine run slightly lower: Yahoo's index and Datastream's are not identical day by day, and QL is sensitive to
quiet days. The next cell shows how much one quiet day matters."""),

("code", """pd.DataFrame({"rebuilt zero days kept": mine.loc[MODELS, "1d"],
              "rebuilt zero days left out": frame(sp_live["zero_day_sensitivity"]).loc[MODELS, "1d"],
              "paper": frame(T["table2"]["r2"])["1d"]})"""),

("md", """Leaving out the two rebuilt days (29 August 2002 and 3 January 2008) lowers TARCH's one-day loss from
{{results.sp500.full.QL.TARCH.0:.3f}} to {{results.sp500.zero_day_sensitivity.TARCH.0:.3f}}. That move is larger
than my whole gap to the paper, from two days out of two thousand. The paper's {{targets.table2.r2.TARCH.0}} is above
both versions, so Datastream probably has no near-zero day there at all. The ranking does not change either way."""),

("md", """### The same comparison with MSE (appendix Table 6, lower half)

The appendix also scores the forecasts with mean squared error, the other loss Patton (2009) shows is robust to a
noisy proxy. MSE depends on the level of volatility, so a few wild days dominate it. The cell prints it with the
same tests."""),

("code", """table("mse")"""),

("md", """MSE comes within {{results.checks.appx6_mse_mean_rel.value:.1%}} of the paper on average, and it tells the same
story with less statistical power: TARCH, APARCH and NGARCH are the significant improvements at one day and one
week, and the evidence fades with the horizon, in my numbers and the paper's. My one-day MSE is higher than the
paper's for every model and by a similar proportion, so the difference is in the data, a few large days, not in the
models."""),

("md", """## 7. Estimation strategies (appendix Tables 1-5)

This is the paper's main subject. For each model, change one thing about the base strategy and report the
percentage change in QL loss (positive means better) with a one-sided Diebold-Mariano test against the base: a
Student t likelihood, 4- and 8-year rolling windows, monthly refits, daily refits. That is 25 more forecast runs, one
with about 2,000 refits per model. The cell prints the gains at one day and at one month, the paper's in brackets.
The paper's "medium" and "long" windows sit under my 4-year and 8-year columns, though the appendix does not say
which is which."""),

("code", """display(table("strategies_1d"))
table("strategies_1m")"""),

("code", """fig("fig4_1m")"""),

("md", """The strategy results replicate closely, cell by cell:

- The expanding window wins. Rolling windows lose in {{results.prose.window_share_negative:.0%}} of the 50 cells (the
  paper: all 50), and lose more at long horizons: TARCH's change at one month with a 4-year window is
  {{results.sp500.strategies.TARCH.window_4y.gain.4:+.1f}}%, the paper's {{targets.appendix_strategies.TARCH.medium_window.4:+.2f}}%.
  In the paper EGARCH suffers most from a short window ({{targets.appendix_strategies.EGARCH.medium_window.4:+.2f}}% at
  one month); in mine EGARCH's change is {{results.sp500.strategies.EGARCH.window_4y.gain.4:+.1f}}% and NGARCH's, at
  {{results.sp500.strategies.NGARCH.window_4y.gain.4:+.1f}}%, is the largest.
- Refit frequency does not matter. No daily or monthly refit changes any loss by more than
  {{results.prose.max_update_gain:.2f}}%.
- Student t helps at one month and not at one day: {{results.prose.student_t_1m_sig}} of 5 models gain significantly
  at one month, {{results.prose.student_t_1d_sig}} at one day, exactly the paper's split.

That last point means the paper's conclusion ("no evidence that the Student t likelihood improves forecasting
ability", p.20) is a little too strong for its own appendix, which says improvements "are possible" at long horizons.
The gains are about 1% of the loss, small but consistent."""),

("md", """### How much do the parameters drift? (appendix Figure 1)

The appendix explains the window results with parameter drift: TARCH's estimates move slowly over 2001-2008. My
weekly TARCH estimates are plotted against the range of the paper's Figure 1."""),

("code", """fig("fig5")"""),

("md", """The drift is the same. Alpha falls from {{results.sp500.tarch_path.alpha[1].start:.4f}} at the end of 2000 to
{{results.sp500.tarch_path.alpha[1].end:.4f}} at the end of 2008 (the paper's figure: about
{{targets.appendix_figure1.alpha_start}} to {{targets.appendix_figure1.alpha_end}}), gamma stays between
{{results.sp500.tarch_path.gamma[1].min:.3f}} and {{results.sp500.tarch_path.gamma[1].max:.3f}}, beta between
{{results.sp500.tarch_path.beta[1].min:.3f}} and {{results.sp500.tarch_path.beta[1].max:.3f}}, and persistence
between {{results.sp500.tarch_path.persistence.min:.4f}} and {{results.sp500.tarch_path.persistence.max:.4f}}. My
omega runs from {{results.sp500.tarch_path.omega.min:.4f}} to {{results.sp500.tarch_path.omega.max:.4f}}, a little
above the paper's {{targets.appendix_figure1.omega_range.0}} to {{targets.appendix_figure1.omega_range.1}}, which is a
level difference between two data sources rather than a different shape. Weight moves from symmetric news (alpha) to bad news (gamma) over the decade."""),

("md", """## 8. Fall 2008 (Table 3 and appendix Table 7)

The paper's central question: did the models fail in the crisis? The window is September to December 2008. The paper
does not say whether a multi-step forecast counts by the day it was made or the day it targets, so I show both:
dated by origin, a forecast counts when it was made inside the window and targets a day inside it; dated by target,
every forecast whose target day is inside counts, including ones made in calm August."""),

("code", """display(table("fall"))
fig("fig3")"""),

("code", """fig("fig1")"""),

("md", """Dated by origin, TARCH's crisis losses match the paper's closely: {{results.sp500.fall.QL.TARCH.0:.3f}} at one
day against {{targets.table3.fall_r2.0}}, {{results.sp500.fall.QL.TARCH.4:.3f}} at one month against
{{targets.table3.fall_r2.4}}, a mean gap of {{results.checks.table3_fall_mean_abs.value:.3f}}. Target dating gives
{{results.sp500.fall_target.QL.TARCH.4:.2f}} at one month, far above the paper, because it includes forecasts made in
August for days in October. So the paper almost certainly dates by origin.

The paper's reading reproduces. One-day losses in the crisis were {{results.prose.tarch_fall_ratio_1d:.2f}} times the
2001-2008 average (paper {{results.prose.paper_fall_ratio_1d:.2f}}): the models react to a big move within a day,
which the chart shows as the forecast line jumping with the absolute returns. One-month losses were
{{results.prose.tarch_fall_ratio_1m:.2f}} times as large (paper {{results.prose.paper_fall_ratio_1m:.2f}}): no GARCH
model expected volatility to stay that high for that long, starting from mid-2008's low level. TARCH is the best
model at every horizon in the crisis, and the other models' crisis losses come within
{{results.checks.appx7_fall_ql_mean_abs.value:.2f}} of the appendix's on average. My one-day crisis losses for the
other four models are lower than the paper's, the largest gap being EGARCH's."""),

("md", """## 9. Other asset classes (Table 4 and appendix Tables 8 and 10)

The paper repeats the exercise on three panels and averages the loss over time and over the assets in each. The
appendix also gives all five models, the share of assets each model wins, and Diebold-Mariano tests against GARCH;
I test the cross-asset average of the daily loss difference. 33 assets times 5 models is 165 more forecast runs."""),

("code", """pan_live = R.panel_tables(cfg, pans)
display(table("panels"))
display(table("panels_fall"))
table("panels_win")"""),

("md", """The rankings replicate and the levels do not.

What replicates: in the two equity panels TARCH beats GARCH at every horizon, at the 1% level at one day, and APARCH
and NGARCH do the same at short horizons, close to the appendix's pattern of stars. On currencies the asymmetric
models do not help, which is the paper's "GARCH is a good descriptor of exchange rate volatility";
{{results.claims.mine.c14?not one of them beats GARCH significantly at any horizon|one difference is significant at
10%, which breaks my registered claim c14, but none at 5%}}. The sign of each model's difference from GARCH agrees with
the appendix in {{results.checks.appx8_sign_agreement.value:.0%}} of cells. In fall 2008 losses at one month are far
higher than at one day in every panel. The winning frequencies are noisier: asymmetric models win most equity assets
and GARCH wins the most currencies, as in the paper, but which asymmetric model wins varies by horizon.

What does not: the levels. My one-day TARCH losses are {{results.panels.fx.full.TARCH.0:.2f}},
{{results.panels.sectors.full.TARCH.0:.2f}} and {{results.panels.countries.full.TARCH.0:.2f}} for currencies, sectors
and countries; the paper's are {{targets.table4.full.fx.0}}, {{targets.table4.full.sectors.0}} and
{{targets.table4.full.countries.0}}. The next cells look for a reason."""),

("code", """display(table("panel_diagnostics"))
pd.DataFrame({p: pan_live[p]["shift_test_1d"] for p in R.PANELS})"""),

("code", """fig("fig7")"""),

("md", """The chart is the argument. Every equity ETF scores below the Student t floor and close to the normal one, a few
even under it: a TARCH forecast for a sector or country fund does about as well as knowing the true variance. (A
loss can dip under the floor here because days with a return of exactly zero, which would score infinitely badly,
are left out, and ETF prices move in whole cents, so tiny returns are rarer than the normal distribution says.) The
paper's equity panel averages of about {{targets.table4.full.sectors.0}} would need every forecast to be about three
times too low, or about six times too high, every day, far worse than the paper's own S&P 500 result
({{targets.table2.r2.TARCH.0}}) from the same model and procedure. Its levels also stay near {{targets.table4.full.sectors.0}} in fall 2008, when every ETF traded
every day, so zero-return days cannot explain them.

What I checked: dropping zero-return days ({{results.panels.countries.zero_days:,}} of
{{results.panels.countries.asset_days:,}} asset-days for the country funds) or not; moving every forecast one day
late or early, which gives {{results.panels.sectors.shift_test_1d.one day late:.2f}} and
{{results.panels.sectors.shift_test_1d.one day early:.2f}} for sectors, nowhere near {{targets.table4.full.sectors.0}};
and, in October, unadjusted prices, a half-cent floor on flat days and open-to-close returns, which all left the
sector losses near the floor. The currency panel is the
exception: the Hong Kong dollar, pegged to the US dollar, scores
{{results.panels.fx.per_asset_tarch_1d.Hong Kong dollar:.2f}} on its own and pulls the panel's average up. The
appendix's winning frequencies come in steps of one eighth, so the paper's currency panel probably had eight
currencies, not ten, and the peg may be one it left out. I cannot reproduce the level of the equity panels and I
report it as an open difference, most likely from Datastream's ETF series or a scoring step the paper does not
describe.

The Hong Kong dollar also trips EGARCH. On a few days between 2002 and 2004, worst of all after the peg's move in
autumn 2003, its one-day forecasts jump to absurd levels (section 15 lists the largest), while the other four models
stay in a normal range on the same days. That is what the fitted EGARCH says, not a failed optimisation: the estimate is the more likely of the
two starts and beats a constant variance. QL grows only with the logarithm of an over-forecast, so those days move
EGARCH's currency-panel average far less than the forecasts themselves suggest. I leave the cell as computed rather
than trim it."""),

("md", """## 10. What a loss difference is worth (Section 3.5)

QL has no units. The paper makes it concrete: assume the true daily volatility is {{config.economics.true_vol:.2%}}, find the forecasts, one too
low and one too high, that score a given average loss, and see how much closer TARCH's pair is to the truth than
GARCH's. The same is done for the 1% VaR and a one-day at-the-money call. The text quotes a GARCH loss of {{config.economics.losses_to_translate.quoted.GARCH}}
"using the rv proxy", but Table 2 prints {{config.economics.losses_to_translate.table2.GARCH}} for that cell. The cell runs both."""),

("code", """s35 = R.section35(cfg, sp)
display(table("section35"))
pd.Series({"S&P 500 daily volatility, 1990-2008": s35["sp500_daily_vol_1990_2008"],
           "vol error reduction with that volatility, under / over": (round(s35["table2_own_vol"]["vol_reduction_under"], 1), round(s35["table2_own_vol"]["vol_reduction_over"], 1))})"""),

("md", """With Table 2's {{config.economics.losses_to_translate.table2.GARCH}} the paper's numbers come out exactly: forecasts of
{{results.section35.table2.x_garch_under:.4f}} and {{results.section35.table2.x_garch_over:.4f}} for GARCH, and
reductions of {{results.section35.table2.vol_reduction_under:.1f}}% and {{results.section35.table2.vol_reduction_over:.1f}}%
in volatility, VaR and the option price. With the text's {{config.economics.losses_to_translate.quoted.GARCH}} they would be
{{results.section35.quoted.vol_reduction_under:.1f}}% and {{results.section35.quoted.vol_reduction_over:.1f}}%. So the
{{config.economics.losses_to_translate.quoted.GARCH}} is a typo for {{config.economics.losses_to_translate.table2.GARCH}}. My October notebook took the text at its word and said the paper's percentages did not
follow from its losses; that was wrong.

Two smaller points. The paper says {{config.economics.true_vol:.2%}} is the S&P 500's daily volatility over 1990-2008; in my data it is
{{results.section35.sp500_daily_vol_1990_2008:.2%}}. It does not matter: QL depends only on x divided by the true
volatility, so the percentages are the same with my figure. And the VaR and option-price reductions equal the
volatility reduction because, for a one-day horizon, both are almost linear in the volatility forecast."""),

("md", """## 11. Was fall 2008 unusual over 80 years? (Section 4, Table 5)

To put the crisis in context, the paper fits TARCH once on all daily market returns from 1926 to 2008 and reports
in-sample losses for three windows. I use the CRSP value-weighted market from French's library, with both error
distributions because the paper's caption and text disagree."""),

("code", """sims = pd.read_parquet(forecast.CACHE / "table6_simulations.parquet")
ins_live = R.insample_tables(cfg, mkt, sims)
table("table5")"""),

("md", """The paper prints this table to one decimal, and mine rounds to it in most cells; the mean gap is
{{results.checks.table5_mean_abs.value:.2f}}. Over 1926-2008 losses rise from {{results.in_sample.t.table5.full.0:.2f}}
at one day to {{results.in_sample.t.table5.full.4:.2f}} at one month; in the calm years before the crisis they are
flat around 1.4; in the crisis the one-day loss is {{results.in_sample.t.table5.crisis.0:.2f}}, no worse than usual,
and the one-month loss {{results.in_sample.t.table5.crisis.4:.2f}}, about {{results.prose.t5_crisis_ratio_1m:.1f}}
times the long-run level. My crisis one-month loss is below the paper's {{targets.table5.crisis_2008.4}}, more so with
Student t errors than Gaussian ({{results.in_sample.normal.table5.crisis.4:.2f}}), which suggests the paper's table
may be the Gaussian fit its text describes."""),

("md", """## 12. How likely was a fall like 2008? (Table 6)

Two answers. Historically: how often did a four-month window before September 2008 have average losses at least as
large as the crisis? By simulation: generate {{results.in_sample.n_simulations:,}} histories of {{targets.table6.years_simulated}} years from the fitted
TARCH-t model, re-estimate the model on each, and count how often its last four months are that bad. Re-estimating
builds estimation error into the answer, as in the paper. The simulations were run by run_all and are read from the
cache."""),

("code", """display(table("table6"))
fig("fig6")"""),

("md", """The historical probabilities replicate: {{results.in_sample.t.historical.0:.1f}}% at one day (paper
{{targets.table6.historical.0}}%) and {{results.in_sample.t.historical.4:.1f}}% at one month (paper
{{targets.table6.historical.4}}%), a mean gap of {{results.checks.table6_historical_mean_abs_pp.value:.1f}} points.

The simulated ones replicate at long horizons and not at the shortest: {{results.in_sample.simulated.0:.1f}}% at one
day against the paper's {{targets.table6.simulated.0}}%, a gap of many standard errors
({{results.in_sample.simulated_se.0:.1f}} points), and {{results.in_sample.simulated.4:.1f}}% at one month against
{{targets.table6.simulated.4:.1f}}%. The registered tolerance of 3 points on average fails narrowly
({{results.checks.table6_simulated_mean_abs_pp.value:.1f}}). The paper does not say how its simulations start or which
error distribution it uses for the crisis losses it compares against, and the one-day probability is sensitive to
both, because the crisis loss sits near the middle of the simulated distribution.

The paper's conclusion holds on both measures. For one-day forecasts, fall 2008 was an ordinary season in a GARCH
world. For one-month forecasts it was a roughly one-in-a-hundred event: rare, but inside a 99% band, so it is not a
rejection of the model. What the models could not foresee was that volatility would stay that high for months."""),

("md", """## 13. After the paper: 2009 to {{results.prose.ext_end_year}}

The same base strategy, unchanged, run on the S&P 500 from January 2009 to {{results.extension.end}}: all five models,
both baselines, and the Covid crash (mid-February to May 2020), dated by target day because the window is short."""),

("code", """ext_live = R.extension_tables(cfg, sp)
display(table("extension"))
display(table("covid"))
fig("fig8")"""),

("md", """The paper's ranking mostly holds out of sample. All four asymmetric models beat GARCH at one day at the 1% level,
losses rise with the horizon, and every model beats the historical variance. The one change: TARCH is no longer the
single best model at one day. APARCH ({{results.extension.full.QL.APARCH.0:.3f}}), NGARCH
({{results.extension.full.QL.NGARCH.0:.3f}}) and EGARCH ({{results.extension.full.QL.EGARCH.0:.3f}}) all edge it out
({{results.extension.full.QL.TARCH.0:.3f}}), by much less than any of them beats GARCH
({{results.extension.full.QL.GARCH.0:.3f}}). Losses are higher than in 2001-2008 overall, because the long bull market had many
abrupt volatility spikes from very calm levels.

Covid is the 2008 story again, sharper. One-day losses stayed near normal (TARCH {{results.prose.covid_tarch_1d:.2f}}),
while one-month losses reached {{results.prose.covid_tarch_1m:.1f}}: from the calm of January 2020 no GARCH model
could foresee a month of 2008-level volatility a few weeks later."""),

("md", """## 14. Registered checks and claims

Every tolerance and claim below was written into config.yaml and committed before the full run. Tolerances marked
"seen" were set after the October version had shown those results; the rest were set blind. Each claim is scored on
my numbers and, as a control, on the paper's own printed numbers."""),

("code", """display(table("checks"))
table("claims")"""),

("md", """{{results.prose.checks_pass}} of {{results.prose.checks_n}} checks pass. The two failures were expected or
borderline: the panel levels (section 9), registered knowing October had missed them, and the simulated probabilities
({{results.checks.table6_simulated_mean_abs_pp.value:.1f}} points against a tolerance of 3).

All {{results.prose.claims_paper_n}} claims hold on the paper's own numbers, so I registered them correctly.
{{results.prose.claims_mine_n}} hold on mine. The ones that fail:

{{results.claims.mine.c4?|- c4: my TARCH edge over GARCH is still significant at 10% at one month, where the paper's is not (a borderline p-value, see section 6).}}
{{results.claims.mine.c14?|- c14: on currencies one asymmetric model beats GARCH at 10% at one horizon, where the paper finds none.}}
{{results.claims.mine.c15?|- c15: my one-day panel losses rise by more than 10% in fall 2008, while the paper's barely move.}}
{{results.claims.mine.c13?|- c13: TARCH does not beat GARCH at every horizon on both equity panels.}}

None of these changes the paper's conclusions; each is a borderline significance call or part of the panel-level gap.
After 2008, {{results.prose.claims_ext_n}} of the {{results.prose.claims_ext_total}} S&P 500 claims I carried forward
hold; {{results.claims.extension.c2?another claim|TARCH losing first place at one day}} is the exception."""),

("md", """## 15. Do the numbers make sense?

- The losses sit where theory says. A perfect forecast scores {{results.prose.floor_normal:.2f}} with normal returns
  and {{results.prose.floor_t:.2f}} with fat tails; S&P 500 losses of {{results.prose.table2_best_1d_loss:.2f}} to {{results.sp500.full.QL.NGARCH.4:.2f}} are just above that, and crisis
  losses are higher.
- The ranking makes economic sense. The leverage effect is one of the most reliable facts about equity returns, so
  asymmetric models should win, and their edge should fade with the horizon because today's sign says little about
  next month.
- No look-ahead. Each refit uses returns up to its own close, and a test changes all returns after a date and checks
  that earlier forecasts do not move.
- The estimates look right: persistence between {{results.sp500.tarch_path.persistence.min:.3f}} and {{results.sp500.tarch_path.persistence.max:.3f}}, gamma far above alpha, the same drift as the paper's figure.
- Every gap is explained or flagged, and none was tuned away.

One more check, the one that would have caught my optimiser problems early. For every cached run, the cell takes
the largest one-day forecast and compares it with the run's own median and with the largest forecast of the other
four models on the same series. A volatile market makes every model spike together; a runaway fit makes one spike
alone."""),

("code", """R.spike_table().head(10)"""),

("md", """{{results.sanity.n_own_over_100}} runs have a one-day forecast more than 100 times their own median. All of
them are on managed currencies (the Hong Kong dollar around its 2003 peg move, the won and the rupee in late 2008),
and on those series every model spikes together, so that is the market. Against the other models on the same series,
{{results.sanity.n_flagged}} run stands more than {{results.sanity.limit:.0f}} times above the rest: EGARCH on the Hong
Kong dollar, discussed in section 9. Before the two-start rule this check would have flagged the runaway EGARCH runs.
The stuck NGARCH fits forecast too low, not too high, so they needed the likelihood comparison of section 5
instead."""),

("md", """## 16. Re-evaluation

### What replicates

- Table 2: all 25 cells within {{results.checks.table2_ql_max_abs.value:.3f}}, the same one-day ranking, and the
  same significance pattern against GARCH. The historical-variance baseline and MSE also match the appendix.
- The estimation strategies of appendix Tables 1-5: longest window best, refit frequency irrelevant, Student t
  helping only at one month, in sign and mostly in size.
- Table 3 and appendix Table 7: the crisis hurts one-month forecasts, not one-day ones, and TARCH stays best.
- The panel rankings of appendix Table 8: asymmetry pays for equities, not for currencies.
- Section 3.5, exactly, once the typo is corrected; Table 5 to the printed decimal in most cells; the historical half
  of Table 6; the parameter drift of appendix Figure 1.

### What does not replicate

- The loss levels of the three panels (Table 4 and appendix Tables 8 and 10), by about
  {{results.checks.table4_mean_abs.value:.1f}} on average.
- The simulated one-day probability of Table 6 ({{results.in_sample.simulated.0:.0f}}% against
  {{targets.table6.simulated.0}}%).
- The realized-variance half of Tables 2 and 3, which needs TAQ data.

### Why, in order of how much I think it matters

1. The panel levels. My equity ETF losses sit at the floor a correct forecast reaches; the paper's are far above any
   forecast as good as its own S&P 500 one. Something in the paper's ETF data or scoring differs, and I could not find
   it. It does not touch the rankings, which replicate.
2. The simulation details. How the simulated histories start, and whether the crisis losses compared against come from
   the Gaussian or the t fit, move the one-day probability, which sits in the middle of its distribution.
3. Data vintage. Yahoo is not Datastream; two quiet days move TARCH's one-day loss from
   {{results.sp500.full.QL.TARCH.0:.3f}} to {{results.sp500.zero_day_sensitivity.TARCH.0:.3f}}.
4. Small sample differences in the panels: {{results.panels.countries.n_assets}} country funds instead of 17, and ten currencies where the paper's
   appendix suggests eight.

### What I got wrong along the way

- In October I said the paper's Section 3.5 percentages did not follow from its own losses. They do; the text has a
  typo. (HISTORY.md, entry 1.)
- My first full run let the weekly optimiser walk off for EGARCH on several series, and its forecasts exploded. I
  caught it from absurd table values and added a guard that refitted from the package's default start when a fit
  looked wrong. That took three more full runs to get right, and it still missed two problems that only showed when I
  checked the write-up against the tables: EGARCH on the 4-year window lost many times more at one day than in the
  appendix, and NGARCH's fall 2008 loss on currencies was far above the paper's. Both came from warm starts. The fix was
  to always try a second, textbook start. (HISTORY.md, entry 4.)
- A first-fit check that refused a boundary estimate (beta = 1 on two years of euro data) stopped one run; the MLE on
  the boundary is now kept.

### Against my proposal

| Proposal step | Status |
|---|---|
| Data from Yahoo, FRED and French | done |
| ARCH tests before modelling | done (section 2) |
| Walk-forward engine, six strategies | done, 200 runs |
| Table 2 and appendix Table 6 with baselines and tests | done |
| Appendix Tables 1-5 | done |
| Table 3 and appendix Table 7 | done |
| Table 4 and appendix Tables 8 and 10 | done; levels do not match |
| Section 3.5 | done; typo found |
| Tables 5 and 6 | done; simulated one-day probability off |
| Appendix Figure 1 | done |
| 2009 to the latest data | done |

### Changes after pre-registration

One. The two starting points of section 5: config.yaml says each refit starts from the previous estimate. It still
does, but every refit also runs from textbook values, and the more likely valid estimate is kept. Without it EGARCH's
numbers were meaningless on several series and NGARCH was stuck in a poor optimum on several currencies. Every run was
redone under the final rule.

### If I took this further

- A free realized-variance proxy from five-minute index data, for the rv half of Tables 2 and 3.
- Models built for long horizons, such as component GARCH or HAR on realized variance, to see whether they close the
  one-month gap in crises.
- The Model Confidence Set (Hansen, Lunde and Nason) instead of pairwise tests, as the paper's footnote 1 suggests."""),

("md", """## Wrap up

Did GARCH volatility forecasts break down in 2008? No, and this replication says so with the paper's own numbers
nearly reproduced from free data. One-day forecasts were as good in the crisis as in any other season: TARCH's
one-day loss in fall 2008 was {{results.prose.tarch_fall_ratio_1d:.2f}} times its 2001-2008 level, and losses that
large happened in about half of all four-month windows since 1926. One-month forecasts were badly wrong, at
{{results.prose.tarch_fall_ratio_1m:.2f}} times the usual loss, a roughly one-in-a-hundred event under the model, and
the Covid crash repeated the pattern. The practical guide holds too: use an asymmetric model (TARCH), the longest
history, and a weekly refit, and do not expect a Student t likelihood to buy much. The main caveats are the panel loss
levels, which I could not reproduce, and the missing realized-variance proxy."""),

("md", """## References

- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. Journal of Econometrics 31, 307-327.
- Brownlees, C., Engle, R. and Kelly, B. (2011). A practical guide to volatility forecasting through calm and storm.
  Journal of Risk 14(2), 3-22, and its online appendix.
- Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. Journal of Business and Economic
  Statistics 13, 253-263.
- Ding, Z., Engle, R. and Granger, C. (1993). A long memory property of stock market returns and a new model.
  Journal of Empirical Finance 1, 83-106.
- Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom
  inflation. Econometrica 50, 987-1007.
- Engle, R. F. (1990). Discussion: stock market volatility and the crash of '87. Review of Financial Studies 3, 103-106.
- Glosten, L. R., Jagannathan, R. and Runkle, D. E. (1993). On the relation between the expected value and the
  volatility of the nominal excess return on stocks. Journal of Finance 48, 1779-1801.
- Hansen, P. R., Lunde, A. and Nason, J. M. (2003). Choosing the best volatility models: the model confidence set
  approach. Oxford Bulletin of Economics and Statistics 65, 839-861.
- McLeod, A. I. and Li, W. K. (1983). Diagnostic checking ARMA time series models using squared-residual
  autocorrelations. Journal of Time Series Analysis 4, 269-273.
- Nelson, D. B. (1991). Conditional heteroskedasticity in asset returns: a new approach. Econometrica 59, 347-370.
- Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation
  consistent covariance matrix. Econometrica 55, 703-708.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. Journal of Econometrics
  160, 246-256 (the 2009 working paper the authors cite).
- RiskMetrics (1996). RiskMetrics technical document, 4th ed. J.P. Morgan/Reuters.
- Tsay, R. S. (2010). Analysis of Financial Time Series, 3rd ed. Wiley, Chapter 3.
- French, K. R. Data library, https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
- Federal Reserve Bank of St. Louis. FRED H.10 exchange-rate series."""),
]


def build(ctx: dict) -> nbf.NotebookNode:
    cells = []
    for kind, text in CELLS:
        if kind == "md":
            cells.append(nbf.v4.new_markdown_cell(render_text(text, ctx)))
        else:
            cells.append(nbf.v4.new_code_cell(text))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def markdown_of(nb) -> list[str]:
    return [c["source"] for c in nb["cells"] if c["cell_type"] == "markdown"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    nb = build(load_context(ROOT))
    if args.check:
        current = nbf.read(OUT, as_version=4) if OUT.exists() else None
        if current is None or markdown_of(current) != markdown_of(nb):
            print("out of date:", OUT.relative_to(ROOT))
            sys.exit(1)
        print("up to date")
    else:
        OUT.parent.mkdir(exist_ok=True)
        nbf.write(nb, OUT)
        print(OUT.relative_to(ROOT))
