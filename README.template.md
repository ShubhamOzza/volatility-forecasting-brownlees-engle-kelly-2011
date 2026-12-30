# Did GARCH volatility forecasts break down in the 2008 crisis?

A replication of Brownlees, Engle and Kelly (2011), "A practical guide to volatility forecasting through calm and storm" (Journal of Risk 14(2), 3-22), with its online appendix, done for my portfolio of paper replications.

The paper forecasts daily volatility with five GARCH models from one day to one month ahead, refits them every week as a risk desk would, and asks which model and which estimation choices work best, and whether the models failed in the autumn of 2008. I rebuilt the whole exercise from free data: five models on the S&P 500 under six estimation strategies (200 walk-forward runs in all), the appendix's historical-variance baseline and Diebold-Mariano tests, panels of 10 currencies, 9 sector ETFs and 14 country ETFs, the 1926-2008 in-sample test with {{results.in_sample.n_simulations}} simulations, and the paper's translation of losses into VaR and option-price errors. Then I ran the same code from 2009 to {{results.extension.end}}.

**Start with the notebook: [`notebooks/BEK_2011_Replication.ipynb`](notebooks/BEK_2011_Replication.ipynb).** Project page: [shubhamozza.github.io/volatility-forecasting-brownlees-engle-kelly-2011](https://shubhamozza.github.io/volatility-forecasting-brownlees-engle-kelly-2011/).

## Results in one table

Average QL loss on the S&P 500, 2001-2008, base strategy, squared-return proxy. Mine first, the paper's in brackets from appendix Table 6, which adds the HIS baseline and the test stars; it matches Table 2 except GARCH at one day ({{targets.appendix_table6.ql_r2.GARCH.0}} there, {{targets.table2.r2.GARCH.0}} in Table 2). Stars: one-sided Diebold-Mariano test against GARCH at 10%, 5% and 1%.

{{table:table2}}

The main table comes back within {{results.checks.table2_ql_mean_abs.value:.3f}} on average, with the paper's one-day ranking ({{results.checks.table2_rank_1d_identical.value}}) and its pattern of significance. In fall 2008 TARCH's one-day loss was {{results.prose.tarch_fall_ratio_1d:.2f}} times its 2001-2008 level and its one-month loss {{results.prose.tarch_fall_ratio_1m:.2f}} times (paper {{results.prose.paper_fall_ratio_1d:.2f}} and {{results.prose.paper_fall_ratio_1m:.2f}}): the crisis hurt long-horizon forecasts, not short ones.

## What matched and what did not

| Part of the paper | Result |
|---|---|
| Table 2, five models, base strategy | within {{results.checks.table2_ql_mean_abs.value:.3f}}, same ranking |
| Appendix Tables 1-5, estimation strategies | expanding window best in {{results.prose.window_share_negative:.0%}} of cells; refit frequency changes losses by at most {{results.prose.max_update_gain:.2f}}%; Student t helps at one month for {{results.prose.student_t_1m_sig}} of 5 models and at one day for {{results.prose.student_t_1d_sig}}, as in the paper |
| Table 3 and appendix Table 7, fall 2008 | TARCH within {{results.checks.table3_fall_mean_abs.value:.3f}}; TARCH best at every horizon |
| Appendix Table 8, model rankings on panels | asymmetric models win for equities, not currencies; signs agree in {{results.checks.appx8_sign_agreement.value:.0%}} of cells |
| Table 4, panel loss levels | **does not replicate**: mine sit near the perfect-forecast floor ({{results.prose.floor_normal:.2f}}), the paper's equity panels near {{targets.table4.full.sectors.0}} |
| Section 3.5, VaR and option errors | exact, once a typo in the text ({{config.economics.losses_to_translate.quoted.GARCH}} for Table 2's {{config.economics.losses_to_translate.table2.GARCH}}) is corrected |
| Table 5, in-sample losses since 1926 | within {{results.checks.table5_mean_abs.value:.2f}} of the one-decimal table |
| Table 6, exceedance probabilities | historical within {{results.checks.table6_historical_mean_abs_pp.value:.1f}} points; simulated one-day probability {{results.in_sample.simulated.0:.0f}}% against {{targets.table6.simulated.0}}% |
| Registered checks | {{results.prose.checks_pass}} of {{results.prose.checks_n}} pass |
| Registered claims | {{results.prose.claims_mine_n}} of {{results.prose.claims_n}} hold on my numbers, {{results.prose.claims_paper_n}} on the paper's; {{results.prose.claims_ext_n}} of {{results.prose.claims_ext_total}} hold after 2008 |

{{table:claims}}

## Changes after pre-registration

One. Each weekly fit still starts from the previous week's estimate, but it now also starts from textbook values scaled to the data, and the more likely of the stationary estimates that beat a constant variance is kept. With warm starts alone, EGARCH's optimiser walked off on a few series and its forecasts exploded, and NGARCH stayed stuck for years in a poor local optimum on several currencies. The textbook start gave a materially better fit (more than one log-likelihood point) in {{results.fits.EGARCH.material_share:.1%}} of EGARCH refits and {{results.fits.NGARCH.material_share:.1%}} of NGARCH refits. All 200 runs were redone under the final rule.

## What is in the repo

| Path | What it is |
|---|---|
| `notebooks/BEK_2011_Replication.ipynb` | the write-up: every table, computed live from the cached forecasts, next to the paper's |
| `src/bek11/` | the package: data, models, walk-forward engine, losses and tests, in-sample tables, Section 3.5, figures |
| `config.yaml` | every setting, tolerance and claim, committed before the full run |
| `paper/targets.json` | every number copied from the paper and its appendix, with page and table |
| `reports/results.json` | everything the full run produced |
| `figures/` | the charts |
| `tests/` | unit tests of the maths and sync tests for the documents |
| `HISTORY.md` | research log, one entry per commit |
| `docs/proposal.md` | the plan written before the build |
| `MODEL_CARD.md` | what the forecasting method is for and where it fails |
| `notebooks/_october_version.ipynb` | the earlier version, kept for comparison |

## How to run it

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m bek11.run_all      # data, 200 forecast runs, 5,000 simulations, results.json, figures
python tools/render.py                      # README.md and docs/index.html from the results
python tools/make_notebook.py               # notebook text from the results
jupyter nbconvert --to notebook --execute --inplace notebooks/BEK_2011_Replication.ipynb
PYTHONPATH=src python -m pytest tests
```

The full run takes about ten minutes on 8 cores. Every simulated forecast and simulation is seeded.

## Data

- S&P 500 total return (^SP500TR) and price (^GSPC) indexes, and the sector and country ETFs: Yahoo Finance.
- Exchange rates: FRED H.10 noon buying rates, all quoted as dollars per unit of foreign currency.
- Daily CRSP value-weighted market since 1926: Ken French's data library ({{results.meta.french_vintage}}).

The code downloads everything into `data/`, which is not committed. The paper used Datastream and NYSE-TAQ, which are not free.

## Limitations

- Only the squared-return proxy. The paper's realized-variance results need intraday TAQ quotes.
- The panel loss levels do not match the paper's, and I could not find why; the rankings do match.
- 14 country ETFs instead of the paper's 17 or 18, because World, Emerging Markets and BRIC funds did not exist in 1996.
- Yahoo is not Datastream: leaving out the two rebuilt days in the scoring window moves TARCH's one-day S&P loss from {{results.sp500.full.QL.TARCH.0:.3f}} to {{results.sp500.zero_day_sensitivity.TARCH.0:.3f}}.
- EGARCH's one-day forecasts for the Hong Kong dollar explode on a few days between 2002 and 2004, worst after the 2003 peg move, while the other models' do not. I report the panel average as computed.

## Links

- Paper: [Journal of Risk](https://www.risk.net/journal-risk/2161026/practical-guide-volatility-forecasting-through-calm-and-storm); online appendix: [ctbrownlees.github.io](https://ctbrownlees.github.io/docs/volfor-appendix.pdf)
- Project page: [shubhamozza.github.io/volatility-forecasting-brownlees-engle-kelly-2011](https://shubhamozza.github.io/volatility-forecasting-brownlees-engle-kelly-2011/)
- Portfolio: [shubhamozza.github.io/shubhamoza.github.io](https://shubhamozza.github.io/shubhamoza.github.io/)
