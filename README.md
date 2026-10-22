# Volatility forecasting through calm and storm: replicating Brownlees, Engle & Kelly (2011)

A replication of Christian Brownlees, Robert Engle and Bryan Kelly, *A Practical Guide to Volatility Forecasting through Calm and Storm* (Journal of Risk, 2011). It covers five GARCH-family models, weekly re-estimation, QL-loss scoring at five horizons, and the fall-2008 crisis tests. An extension then runs the same strategy from 2009 to September 2026.

Everything is in one notebook: [`BEK_2011_Replication.ipynb`](BEK_2011_Replication.ipynb).

## What was replicated

Forecasts are scored from January 2001 to December 2008, with estimation data from January 1990.

| Paper | Result here |
|---|---|
| Table 2: QL loss, 5 models × 5 horizons (S&P 500, squared-return proxy) | mean absolute gap 0.007; same one-day ranking (TARCH, APARCH, EGARCH, NGARCH, GARCH) |
| Table 3: TARCH, fall 2008 | 1.41 / 1.54 / 1.84 / 2.23 / 2.83 vs 1.46 / 1.56 / 1.99 / 2.31 / 2.88 |
| Table 5: in-sample losses 1926–2008 (paper to one decimal) | most cells round to the paper's; crisis one-month 3.5 vs 4.1 |
| Table 6: historical probability of fall 2008 losses | 52 / 38 / 11 / 4.0 / 1.4% vs 54.5 / 38.2 / 12.3 / 3.6 / 1.3% |
| Table 6: simulated probability (5,000 simulations) | 58 / 40 / 9.8 / 2.6 / 1.3% vs 53.8 / 35.4 / 11.4 / 3.9 / 2.0% |
| Section 3.5: implied volatility forecasts | 1.07% / 2.17% for both models vs the paper's 1.05% / 2.22% (GARCH) and 1.07% / 2.17% (TARCH) |

**What doesn't match: Table 4's loss levels for the sector and country ETF panels.** Mine are about 1.25 against the paper's 2.2. That's because 1.27 is the expected loss of a *perfect* forecast with normal returns, and my ETF losses sit right at that floor. The notebook shows this, along with the alternatives I tested: forecasts shifted by a day, unadjusted prices, other handling of zero-return days, and open-to-close returns. None comes close to the paper's figures. The shape of the table does reproduce: losses grow with the horizon, and fall 2008 is far worse at one month than at one day.

Two smaller points:
- **The paper's 4.3–7.7% figure doesn't follow from its own losses.** It's the error reduction from GARCH to TARCH in Section 3.5; its own losses of 0.247 and 0.243 give 0.6–1.1%.
- **The paper doesn't say how its crisis window counts multi-step forecasts.** Counting a forecast when both its origin and its target fall in the window fits Table 3. The notebook shows both readings.

![TARCH forecasts](figures/tarch_forecasts.png)

## Beyond the paper

From January 2009 to September 2026 the paper's ranking still holds. At one day the asymmetric models beat GARCH (TARCH 1.573, NGARCH 1.562, GARCH 1.620), and by one month they're level. The Covid crash repeats 2008 more sharply: one-day losses stay near normal, while three-week to one-month losses jump to 9–13.

## Data

| Series | Source |
|---|---|
| S&P 500 total return and price indices | Yahoo Finance (^SP500TR, ^GSPC) |
| Ten US-dollar exchange rates | FRED (H.10) |
| Nine sector SPDRs and 14 iShares country ETFs, dividend-adjusted | Yahoo Finance |
| CRSP value-weighted market, daily from 1926 | Kenneth French's data library |

The paper also uses realized volatility built from TAQ intraday quotes. TAQ isn't free, so the "rv" columns aren't replicated. The price files and the cached forecasts are in `data/`; delete the `sp500_*`, `panel_*` and `table6_*` files to recompute everything (about 30 minutes).

## Running it

```bash
pip install -r requirements.txt
jupyter notebook BEK_2011_Replication.ipynb
```

## References

- Brownlees, C., Engle, R. and Kelly, B. (2011). A practical guide to volatility forecasting through calm and storm. *Journal of Risk*, 14(2), 3–22.
- Glosten, L., Jagannathan, R. and Runkle, D. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. *Journal of Finance*, 48(5), 1779–1801.
- Patton, A. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246–256.
