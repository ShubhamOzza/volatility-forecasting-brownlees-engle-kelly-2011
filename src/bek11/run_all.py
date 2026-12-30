"""One command for the whole replication:

    python -m bek11.run_all

downloads the data (cached in data/), runs every forecast and the 5,000 simulations (cached in data/forecasts/),
builds every table against the paper, scores the checks and claims, and writes reports/results.json and figures/.
"""
from __future__ import annotations

import json
import os
import platform
import time
import warnings
from datetime import date

import numpy as np

from . import data, diagnostics, figures, insample, jobs, losses, replicate
from .config import ROOT, load_config, load_targets

ASYM = replicate.ASYM
PANEL_NAMES = {"fx": "Exchange rates", "sectors": "Equity sectors", "countries": "Country ETFs"}
STRAT_NAMES = {"student_t": "Student t", "window_4y": "4-year window", "window_8y": "8-year window",
               "update_monthly": "monthly refit", "update_daily": "daily refit"}


def _cells(mine, paper=None, fmt="{:.3f}", stars=None, pstars=None):
    out = []
    for i, v in enumerate(mine):
        s = fmt.format(v) + (stars[i] if stars else "")
        if paper is not None:
            ps = fmt.format(paper[i]) + (pstars[i] if pstars else "")
            s += f" ({ps})"
        out.append(s)
    return out


def build_tables(res: dict, t: dict, cfg: dict) -> dict:
    LAB, models = cfg["forecast"]["labels"], cfg["forecast"]["models"]
    sp, pan, ins, ext = res["sp500"], res["panels"], res["in_sample"], res["extension"]
    tabs = {}
    cols = ["Model"] + LAB

    def table(rows, columns=cols):
        return {"columns": columns, "rows": [dict(zip(columns, r)) for r in rows]}

    a6 = t["appendix_table6"]
    rows = [[m] + _cells(sp["full"]["QL"][m], a6["ql_r2"][m], stars=sp["dm"].get(m, {}).get("QL", {}).get("stars"),
                         pstars=a6["ql_r2_stars"].get(m)) for m in models]
    rows.append(["HIS (60-day)"] + _cells(sp["full"]["QL"]["HIS"], a6["ql_r2"]["HIS"], stars=sp["dm"]["HIS"]["QL"]["stars"]))
    rows.append(["EWMA (my addition)"] + _cells(sp["full"]["QL"]["EWMA"], stars=sp["dm"]["EWMA"]["QL"]["stars"]))
    tabs["table2"] = table(rows)
    rows = [[m] + _cells(sp["full"]["MSE"][m], a6["mse_r2"][m], fmt="{:.2f}", stars=sp["dm"].get(m, {}).get("MSE", {}).get("stars"),
                         pstars=a6["mse_r2_stars"].get(m)) for m in models]
    rows.append(["HIS (60-day)"] + _cells(sp["full"]["MSE"]["HIS"], a6["mse_r2"]["HIS"], fmt="{:.2f}", stars=sp["dm"]["HIS"]["MSE"]["stars"]))
    rows.append(["EWMA (my addition)"] + _cells(sp["full"]["MSE"]["EWMA"], fmt="{:.2f}", stars=sp["dm"]["EWMA"]["MSE"]["stars"]))
    tabs["mse"] = table(rows)
    a7 = t["appendix_table7"]
    rows = [[m] + _cells(sp["fall"]["QL"][m], a7["ql_r2"][m]) for m in models]
    rows.append(["HIS (60-day)"] + _cells(sp["fall"]["QL"]["HIS"], a7["ql_r2"]["HIS"]))
    rows.append(["EWMA (my addition)"] + _cells(sp["fall"]["QL"]["EWMA"]))
    rows.append(["TARCH, dated by target day"] + _cells(sp["fall_target"]["QL"]["TARCH"]))
    tabs["fall"] = table(rows)

    pv = replicate.paper_view(t)
    for hi, hl in ((0, "1d"), (4, "1m")):
        rows = []
        for m in models:
            rows.append([m] + [f"{sp['strategies'][m][s]['gain'][hi]:+.2f}{sp['strategies'][m][s]['stars'][hi]} "
                               f"({pv['strat_gain'][m][s][hi]:+.2f}{pv['strat_stars'][m][s][hi]})" for s in STRAT_NAMES])
        tabs[f"strategies_{hl}"] = table(rows, ["Model"] + list(STRAT_NAMES.values()))

    rows = []
    for p in replicate.PANELS:
        for m in models:
            rows.append([PANEL_NAMES[p], m] + _cells(pan[p]["full"][m], t["appendix_table8"][p][m],
                                                     stars=pan[p]["dm"].get(m, {}).get("stars"),
                                                     pstars=t["appendix_table8"][p + "_stars"].get(m)))
    tabs["panels"] = table(rows, ["Panel"] + cols)
    rows = []
    for p in replicate.PANELS:
        for m in models:
            rows.append([PANEL_NAMES[p], m] + _cells(pan[p]["fall"][m], t["appendix_table10"][p][m]))
    tabs["panels_fall"] = table(rows, ["Panel"] + cols)
    rows = []
    for p in replicate.PANELS:
        for m in models:
            rows.append([PANEL_NAMES[p], m] + [f"{a:.0f} ({b})" for a, b in zip(pan[p]["win"][m], t["appendix_table8"][p + "_win"][m])])
    tabs["panels_win"] = table(rows, ["Panel"] + cols)
    rows = [[PANEL_NAMES[p], str(pan[p]["n_assets"]), f"{pan[p]['zero_days']:,}", f"{pan[p]['asset_days']:,}",
             f"{min(pan[p]['per_asset_tarch_1d'].values()):.3f}", f"{max(pan[p]['per_asset_tarch_1d'].values()):.3f}",
             f"{pan[p]['full']['TARCH'][0]:.3f}", f"{t['table4']['full'][p][0]:.3f}"] for p in replicate.PANELS]
    tabs["panel_diagnostics"] = table(rows, ["Panel", "Assets", "Zero-return days dropped", "Asset-days", "Lowest asset 1d",
                                             "Highest asset 1d", "Panel 1d (mine)", "Panel 1d (paper)"])

    t5 = t["table5"]
    rows = []
    for key, kt, name in (("full", "full_1926_2008", "Jul 1926 - Dec 2008"), ("calm", "calm_2003_2008aug", "Jan 2003 - Aug 2008"),
                          ("crisis", "crisis_2008", "Sep 2008 - Dec 2008")):
        for dist in ("t", "normal"):
            rows.append([name, {"t": "Student t", "normal": "Gaussian"}[dist]] + _cells(ins[dist]["table5"][key], t5[kt], fmt="{:.2f}"))
    tabs["table5"] = table(rows, ["Window", "Errors"] + LAB)
    prim = ins[cfg["in_sample"]["primary_dist"]]
    rows = [["Historical (Student t fit)"] + _cells(prim["historical"], t["table6"]["historical"], fmt="{:.1f}"),
            ["Historical (Gaussian fit)"] + _cells(ins["normal"]["historical"], t["table6"]["historical"], fmt="{:.1f}"),
            ["Simulated"] + _cells(ins["simulated"], t["table6"]["simulated"], fmt="{:.1f}"),
            ["Simulation standard error"] + _cells(ins["simulated_se"], fmt="{:.1f}")]
    tabs["table6"] = table(rows, ["Probability (%)"] + LAB)

    e35, s35 = res["section35"], t["section35"]
    rows = []
    for k, name in (("x_garch_under", "GARCH forecast, too low"), ("x_garch_over", "GARCH forecast, too high"),
                    ("x_tarch_under", "TARCH forecast, too low"), ("x_tarch_over", "TARCH forecast, too high")):
        rows.append([name, f"{e35['quoted'][k]:.4f}", f"{e35['table2'][k]:.4f}", f"{s35[k]:.4f}"])
    for k, name, pk in (("vol", "Volatility error reduction (%)", "vol_error_reduction"),
                        ("var", "1% VaR error reduction (%)", "var_error_reduction"),
                        ("bs", "One-day ATM call error reduction (%)", "bs_error_reduction")):
        rows.append([name, f"{e35['quoted'][k + '_reduction_under']:.1f} to {e35['quoted'][k + '_reduction_over']:.1f}",
                     f"{e35['table2'][k + '_reduction_under']:.1f} to {e35['table2'][k + '_reduction_over']:.1f}",
                     f"{s35[pk + '_low_pct']} to {s35[pk + '_high_pct']}"])
    tabs["section35"] = table(rows, ["Quantity", f"From GARCH {s35['loss_garch_quoted']} (text)",
                                     f"From GARCH {t['table2']['rv']['GARCH'][0]} (Table 2)", "Paper"])

    rows = [[m] + _cells(ext["full"]["QL"][m], stars=ext["dm"].get(m, {}).get("QL", {}).get("stars")) for m in models + ["HIS", "EWMA"]]
    tabs["extension"] = table(rows)
    rows = [[m] + _cells(ext["covid"]["QL"][m]) for m in models + ["HIS", "EWMA"]]
    tabs["covid"] = table(rows)

    rows = []
    for k, v in res["checks"].items():
        val = v["value"] if isinstance(v["value"], str) else f"{v['value']:.4g}"
        tol_key = k if k in cfg["tolerances"] else k.replace("_historical", "").replace("_simulated", "")
        tol_key = "table6_mean_abs_pp" if k.startswith("table6") else tol_key
        rows.append([k, val, str(cfg["tolerances"].get(tol_key, "")), v["registered"], "pass" if v["pass"] else "fail"])
    tabs["checks"] = table(rows, ["Check", "Value", "Tolerance", "Registered", "Result"])
    rows = []
    for cid, spec in cfg["claims"].items():
        e = res["claims"]["extension"].get(cid)
        rows.append([cid, spec["text"], "holds" if res["claims"]["paper"][cid] else "fails",
                     "holds" if res["claims"]["mine"][cid] else "fails", "-" if e is None else ("holds" if e else "fails")])
    tabs["claims"] = table(rows, ["Claim", "Statement", "Paper's numbers", "Mine, 2001-2008", "Mine, 2009-" + ext["end"][:4]])
    rows = [[k, v["first"], v["last"], f"{v['n']:,}"] for k, v in res["data"]["series"].items()]
    tabs["data"] = table(rows, ["Series", "First return", "Last return", "Days"])
    rows = [[d, f"{v['price_return']:+.4f}", f"{v['accrual']:+.4f}", f"{v['rebuilt']:+.4f}"] for d, v in res["data"]["sp500_zero_days"].items()]
    tabs["zero_days"] = table(rows, ["Day", "Price-index return (%)", "Dividend accrual (%)", "Rebuilt return (%)"])
    return tabs


def prose(res: dict, t: dict, cfg: dict) -> dict:
    """Derived numbers quoted in the text, computed here so no document types them."""
    sp, pan, ins, ext = res["sp500"], res["panels"], res["in_sample"], res["extension"]
    models = cfg["forecast"]["models"]
    q = sp["full"]["QL"]
    d2 = np.array([np.array(q[m]) - np.array(t["table2"]["r2"][m]) for m in models])
    lo1 = min(models, key=lambda m: q[m][0])
    hi1 = max(models, key=lambda m: q[m][0])
    prim = ins[cfg["in_sample"]["primary_dist"]]
    gains = {s: [sp["strategies"][m][s]["gain"] for m in models] for s in STRAT_NAMES}
    out = {
        "table2_mean_gap": float(d2.mean()), "table2_n_above": int((d2 > 0).sum()),
        "table2_best_1d": lo1, "table2_worst_1d": hi1,
        "table2_best_1d_loss": q[lo1][0], "table2_worst_1d_loss": q[hi1][0],
        "tarch_garch_1d_gap": q["GARCH"][0] - q["TARCH"][0], "paper_tarch_garch_1d_gap": t["table2"]["r2"]["GARCH"][0] - t["table2"]["r2"]["TARCH"][0],
        "spread_1m": max(q[m][4] for m in models) - min(q[m][4] for m in models),
        "tarch_fall_ratio_1d": sp["fall"]["QL"]["TARCH"][0] / q["TARCH"][0],
        "tarch_fall_ratio_1m": sp["fall"]["QL"]["TARCH"][4] / q["TARCH"][4],
        "paper_fall_ratio_1d": t["table3"]["fall_r2"][0] / t["table3"]["full_r2"][0],
        "paper_fall_ratio_1m": t["table3"]["fall_r2"][4] / t["table3"]["full_r2"][4],
        "his_minus_garch_1d": q["HIS"][0] - q["GARCH"][0],
        "max_update_gain": float(max(abs(g) for s in ("update_daily", "update_monthly") for row in gains[s] for g in row)),
        "window_share_negative": float(np.mean([g < 0 for s in ("window_4y", "window_8y") for row in gains[s] for g in row])),
        "student_t_1m_sig": int(sum(sp["strategies"][m]["student_t"]["stars"][4] != "" and sp["strategies"][m]["student_t"]["gain"][4] > 0 for m in models)),
        "student_t_1d_sig": int(sum(sp["strategies"][m]["student_t"]["stars"][0] != "" and sp["strategies"][m]["student_t"]["gain"][0] > 0 for m in models)),
        "claims_paper_n": int(sum(res["claims"]["paper"].values())), "claims_mine_n": int(sum(res["claims"]["mine"].values())),
        "claims_ext_n": int(sum(res["claims"]["extension"].values())), "claims_n": len(cfg["claims"]),
        "claims_ext_total": len(res["claims"]["extension"]),
        "checks_pass": int(sum(v["pass"] for v in res["checks"].values())), "checks_n": len(res["checks"]),
        "t5_crisis_ratio_1m": prim["table5"]["crisis"][4] / prim["table5"]["full"][4],
        "floor_normal": losses.perfect_forecast_floor_normal(),
        "floor_t": losses.perfect_forecast_floor_t(ins["t"]["params"]["nu"]),
        "ext_years": int(ext["end"][:4]) - 2009 + 1,
        "ext_end_year": ext["end"][:4],
        "covid_tarch_1d": ext["covid"]["QL"]["TARCH"][0], "covid_tarch_1m": ext["covid"]["QL"]["TARCH"][4],
    }
    out["panel_gap_sectors_1d"] = t["table4"]["full"]["sectors"][0] - pan["sectors"]["full"]["TARCH"][0]
    return out


def main():
    warnings.filterwarnings("ignore")
    cfg, t = load_config(), load_targets()
    t0 = time.time()
    sp, fixed = data.sp500(cfg)
    pans = data.panels(cfg)
    mkt, vintage = data.market_1926(cfg)
    n = min(cfg["compute"]["n_jobs"], os.cpu_count() or 1)
    jobs.run_forecasts(cfg, sp, pans, n)
    ins0 = insample.fit_tarch(mkt, "t").params
    crisis = cfg["in_sample"]["windows"]["crisis"]
    n_crisis = int((mkt.loc[crisis[0]:crisis[1]] != 0).sum())
    sims = jobs.run_simulations(cfg, len(mkt), n_crisis, [float(ins0[k]) for k in ("omega", "alpha[1]", "gamma[1]", "beta[1]", "nu")], n)

    oos = cfg["periods"]["out_of_sample"]
    series = {"S&P 500 total return": sp, "CRSP market (French)": mkt}
    for p in replicate.PANELS:
        series.update({f"{PANEL_NAMES[p]}: {k}": v for k, v in pans[p].items()})
    zero = {str(d.date()): {k: float(v) for k, v in row.items()} for d, row in fixed.iterrows()}
    zero_in_oos = [d for d in zero if oos["start"] <= d <= oos["end"]]
    res = {"meta": {"run_date": str(date.today()), "python": platform.python_version(),
                    "packages": _versions(), "french_vintage": vintage},
           "data": {"series": data.describe(series), "sp500_zero_days": zero, "sp500_zero_days_oos": zero_in_oos}}
    dg = cfg["diagnostics"]
    rf = dg["residual_fit"]
    res["diagnostics"] = {
        "clustering_1990_2000": diagnostics.clustering(sp.loc[rf["start"]:rf["end"]], dg["ljung_box_lags"], dg["arch_lm_lags"]),
        "clustering_1990_2008": diagnostics.clustering(sp.loc[:oos["end"]], dg["ljung_box_lags"], dg["arch_lm_lags"]),
        "tarch_residuals_1990_2000": diagnostics.residual_check(sp.loc[rf["start"]:rf["end"]], dg["ljung_box_lags"]),
    }
    res["sp500"], _, _ = replicate.sp500_tables(cfg, sp, zero_in_oos)
    res["panels"] = replicate.panel_tables(cfg, pans)
    res["in_sample"] = replicate.insample_tables(cfg, mkt, sims)
    res["section35"] = replicate.section35(cfg, sp)
    res["extension"] = replicate.extension_tables(cfg, sp)
    res["fits"] = replicate.fit_summary()
    res["sanity"] = replicate.forecast_spikes()
    res["checks"] = replicate.checks(res, t, cfg)
    res["claims"] = {"mine": replicate.score_claims(replicate.my_view(res, cfg)),
                     "paper": replicate.score_claims(replicate.paper_view(t)),
                     "extension": replicate.score_claims(replicate.ext_view(res), cfg["extension_claims"])}
    res["tables"] = build_tables(res, t, cfg)
    res["prose"] = prose(res, t, cfg)

    LAB, models = cfg["forecast"]["labels"], cfg["forecast"]["models"]
    pv = replicate.paper_view(t)
    figs = {
        "fig1": figures.tarch_forecasts(sp, oos["start"], oos["end"]),
        "fig2": figures.table2_vs_paper(res["sp500"]["full"]["QL"], t["table2"]["r2"], models, LAB),
        "fig3": figures.fall_vs_full(res["sp500"]["full"]["QL"]["TARCH"], res["sp500"]["fall"]["QL"]["TARCH"],
                                     t["table3"]["full_r2"], t["table3"]["fall_r2"], LAB),
        "fig4_1m": figures.strategy_heatmap({m: {s: v["gain"] for s, v in d.items()} for m, d in res["sp500"]["strategies"].items()},
                                            pv["strat_gain"], models, list(STRAT_NAMES), list(STRAT_NAMES.values()), 4, "1m"),
        "fig4_1d": figures.strategy_heatmap({m: {s: v["gain"] for s, v in d.items()} for m, d in res["sp500"]["strategies"].items()},
                                            pv["strat_gain"], models, list(STRAT_NAMES), list(STRAT_NAMES.values()), 0, "1d"),
        "fig5": figures.tarch_parameters(t["appendix_figure1"]),
        "fig6": figures.exceedance(res["in_sample"][cfg["in_sample"]["primary_dist"]]["historical"], res["in_sample"]["simulated"],
                                   t["table6"]["historical"], t["table6"]["simulated"], LAB),
        "fig7": figures.panel_floor({p: res["panels"][p]["per_asset_tarch_1d"] for p in replicate.PANELS},
                                    {p: t["table4"]["full"][p][0] for p in replicate.PANELS},
                                    res["prose"]["floor_normal"], res["prose"]["floor_t"], res["in_sample"]["t"]["params"]["nu"]),
        "fig8": figures.yearly_losses({m: {**res["sp500"]["yearly_1d"][m], **res["extension"]["yearly_1d"][m]} for m in ("GARCH", "TARCH")}),
    }
    res["figures"] = figs
    res["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    out = ROOT / "reports" / "results.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=_json_default), encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(ROOT)}; checks {res['prose']['checks_pass']}/{res['prose']['checks_n']}; "
          f"claims mine {res['prose']['claims_mine_n']}/{res['prose']['claims_n']}, paper {res['prose']['claims_paper_n']}")


def _versions() -> dict:
    import arch
    import numba
    import pandas
    import scipy
    import statsmodels
    return {"numpy": np.__version__, "pandas": pandas.__version__, "scipy": scipy.__version__, "arch": arch.__version__,
            "statsmodels": statsmodels.__version__, "numba": numba.__version__}


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


if __name__ == "__main__":
    main()
