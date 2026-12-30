# Did GARCH volatility forecasts break down in the 2008 crisis?

A replication of Brownlees, Engle and Kelly (2011), "A practical guide to volatility forecasting through calm and storm" (Journal of Risk 14(2), 3-22), with its online appendix, done for my portfolio of paper replications.

The paper forecasts daily volatility with five GARCH models from one day to one month ahead, refits them every week as a risk desk would, and asks which model and which estimation choices work best, and whether the models failed in the autumn of 2008. I rebuilt the whole exercise from free data: five models on the S&P 500 under six estimation strategies (200 walk-forward runs in all), the appendix's historical-variance baseline and Diebold-Mariano tests, panels of 10 currencies, 9 sector ETFs and 14 country ETFs, the 1926-2008 in-sample test with 5000 simulations, and the paper's translation of losses into VaR and option-price errors. Then I ran the same code from 2009 to 2026-12-29.

**Start with the notebook: [`notebooks/BEK_2011_Replication.ipynb`](notebooks/BEK_2011_Replication.ipynb).** Project page: [shubhamozza.github.io/volatility-forecasting-brownlees-engle-kelly-2011](https://shubhamozza.github.io/volatility-forecasting-brownlees-engle-kelly-2011/).

## Results in one table

Average QL loss on the S&P 500, 2001-2008, base strategy, squared-return proxy. Mine first, the paper's in brackets from appendix Table 6, which adds the HIS baseline and the test stars; it matches Table 2 except GARCH at one day (1.462 there, 1.46 in Table 2). Stars: one-sided Diebold-Mariano test against GARCH at 10%, 5% and 1%.

| Model | 1d | 1w | 2w | 3w | 1m |
|---|---|---|---|---|---|
| GARCH | 1.451 (1.462) | 1.473 (1.481) | 1.517 (1.520) | 1.573 (1.574) | 1.637 (1.645) |
| TARCH | 1.405*** (1.415***) | 1.434*** (1.442***) | 1.476*** (1.478***) | 1.546** (1.547***) | 1.616* (1.624) |
| EGARCH | 1.411*** (1.420***) | 1.445*** (1.458***) | 1.498* (1.505) | 1.576 (1.592) | 1.656 (1.684) |
| APARCH | 1.406*** (1.417***) | 1.439*** (1.446***) | 1.484*** (1.485***) | 1.556 (1.557*) | 1.626 (1.633) |
| NGARCH | 1.414*** (1.422***) | 1.451*** (1.459***) | 1.499** (1.498*) | 1.578 (1.574***) | 1.663 (1.659) |
| HIS (60-day) | 1.505 (1.518) | 1.525 (1.541) | 1.569 (1.577) | 1.614 (1.626) | 1.669 (1.692) |
| EWMA (my addition) | 1.462 | 1.484 | 1.528 | 1.591 | 1.651 |

The main table comes back within 0.007 on average, with the paper's one-day ranking (TARCH > APARCH > EGARCH > NGARCH > GARCH) and its pattern of significance. In fall 2008 TARCH's one-day loss was 1.00 times its 2001-2008 level and its one-month loss 1.73 times (paper 1.03 and 1.77): the crisis hurt long-horizon forecasts, not short ones.

## What matched and what did not

| Part of the paper | Result |
|---|---|
| Table 2, five models, base strategy | within 0.007, same ranking |
| Appendix Tables 1-5, estimation strategies | expanding window best in 100% of cells; refit frequency changes losses by at most 0.17%; Student t helps at one month for 5 of 5 models and at one day for 0, as in the paper |
| Table 3 and appendix Table 7, fall 2008 | TARCH within 0.038; TARCH best at every horizon |
| Appendix Table 8, model rankings on panels | asymmetric models win for equities, not currencies; signs agree in 81% of cells |
| Table 4, panel loss levels | **does not replicate**: mine sit near the perfect-forecast floor (1.27), the paper's equity panels near 2.236 |
| Section 3.5, VaR and option errors | exact, once a typo in the text (0.247 for Table 2's 0.273) is corrected |
| Table 5, in-sample losses since 1926 | within 0.13 of the one-decimal table |
| Table 6, exceedance probabilities | historical within 0.8 points; simulated one-day probability 60% against 53.8% |
| Registered checks | 15 of 17 pass |
| Registered claims | 15 of 18 hold on my numbers, 18 on the paper's; 4 of 5 hold after 2008 |

| Claim | Statement | Paper's numbers | Mine, 2001-2008 | Mine, 2009-2026 |
|---|---|---|---|---|
| c1 | All four asymmetric models beat GARCH at one day on the S&P 500, significant at 5% | holds | holds | holds |
| c2 | TARCH has the lowest one-day loss of the five models | holds | holds | fails |
| c3 | Every model's loss rises with the horizon | holds | holds | holds |
| c4 | TARCH's gain over GARCH is not significant (10%) at one month | holds | fails | holds |
| c5 | All five models beat the 60-day historical variance at one day | holds | holds | holds |
| c6 | TARCH's fall 2008 one-day loss is less than 10% above its full-sample loss | holds | holds | - |
| c7 | TARCH's fall 2008 one-month loss is 1.5 to 2.5 times its full-sample loss | holds | holds | - |
| c8 | TARCH has the lowest fall 2008 loss of the five models at every horizon | holds | holds | - |
| c9 | Rolling windows lose to the expanding window in at least 80% of model-horizon-window cells | holds | holds | - |
| c10 | No daily or monthly update changes the loss by 1% or more in any model-horizon cell | holds | holds | - |
| c11 | Student t gives no significant (10%) one-day gain for any model | holds | holds | - |
| c12 | Student t gives a significant (10%) one-month gain for at least three of the five models | holds | holds | - |
| c13 | TARCH beats GARCH at every horizon on both equity panels, significant (10%) at one day | holds | holds | - |
| c14 | No asymmetric model beats GARCH significantly (10%) at any horizon on exchange rates | holds | fails | - |
| c15 | On every panel TARCH's fall 2008 one-day loss is within 10% of its full-sample loss and its one-month loss is at least 1.4 times as large | holds | fails | - |
| c16 | In sample, the crisis one-day loss is within 0.15 of the 1926-2008 loss and the crisis one-month loss is at least 1.5 times as large | holds | holds | - |
| c17 | The historical probability of a loss as large as fall 2008's is between 25% and 75% at one day and below 5% at one month | holds | holds | - |
| c18 | The simulated probability at one month is at least 1% | holds | holds | - |

## Changes after pre-registration

One. Each weekly fit still starts from the previous week's estimate, but it now also starts from textbook values scaled to the data, and the more likely of the stationary estimates that beat a constant variance is kept. With warm starts alone, EGARCH's optimiser walked off on a few series and its forecasts exploded, and NGARCH stayed stuck for years in a poor local optimum on several currencies. The textbook start gave a materially better fit (more than one log-likelihood point) in 0.5% of EGARCH refits and 0.0% of NGARCH refits. All 200 runs were redone under the final rule.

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
- Daily CRSP value-weighted market since 1926: Ken French's data library (This file was created by using the 202608 CRSP database.).

The code downloads everything into `data/`, which is not committed. The paper used Datastream and NYSE-TAQ, which are not free.

## Limitations

- Only the squared-return proxy. The paper's realized-variance results need intraday TAQ quotes.
- The panel loss levels do not match the paper's, and I could not find why; the rankings do match.
- 14 country ETFs instead of the paper's 17 or 18, because World, Emerging Markets and BRIC funds did not exist in 1996.
- Yahoo is not Datastream: leaving out the two rebuilt days in the scoring window moves TARCH's one-day S&P loss from 1.405 to 1.390.
- EGARCH's one-day forecasts for the Hong Kong dollar explode on a few days between 2002 and 2004, worst after the 2003 peg move, while the other models' do not. I report the panel average as computed.

## Links

- Paper: [Journal of Risk](https://www.risk.net/journal-risk/2161026/practical-guide-volatility-forecasting-through-calm-and-storm); online appendix: [ctbrownlees.github.io](https://ctbrownlees.github.io/docs/volfor-appendix.pdf)
- Project page: [shubhamozza.github.io/volatility-forecasting-brownlees-engle-kelly-2011](https://shubhamozza.github.io/volatility-forecasting-brownlees-engle-kelly-2011/)
- Portfolio: [shubhamozza.github.io/shubhamoza.github.io](https://shubhamozza.github.io/shubhamoza.github.io/)
