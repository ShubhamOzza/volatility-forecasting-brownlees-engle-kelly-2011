"""Build every table of the paper and its appendix from the cached forecasts, set each next to the paper's numbers,
and score the registered checks and claims. Everything returned here goes into reports/results.json."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import economics, forecast, insample, losses
from .jobs import slug

ASYM = ["TARCH", "EGARCH", "APARCH", "NGARCH"]
PANELS = ["fx", "sectors", "countries"]


def _fc(name: str) -> pd.DataFrame:
    return pd.read_parquet(forecast.CACHE / f"{name}.parquet")


def _params(name: str) -> pd.DataFrame:
    return pd.read_parquet(forecast.CACHE / f"{name}_params.parquet")


def _lst(s) -> list[float]:
    return [float(v) for v in s]


# ---------------------------------------------------------------- S&P 500: models, baselines, tests

def evaluate_set(r: pd.Series, fc: dict, cfg: dict, start, end, dating="origin") -> dict:
    H, LAB = cfg["forecast"]["horizons"], cfg["forecast"]["labels"]
    out = {"QL": {}, "MSE": {}, "n": {}}
    series = {}
    for m, f in fc.items():
        for loss in ("QL", "MSE"):
            ls = [losses.loss_series(r, f, h, start, end, dating, loss) for h in H]
            series[(m, loss)] = ls
            out[loss][m] = [float(s.mean()) for s in ls]
        out["n"][m] = [int(len(s)) for s in series[(m, "QL")]]
    return out, series


def dm_against(series: dict, ref: str, models: list[str], H: list[int]) -> dict:
    """One-sided Diebold-Mariano of each model against `ref`, for both losses and every horizon."""
    out = {}
    for m in models:
        out[m] = {}
        for loss in ("QL", "MSE"):
            rows = []
            for i, h in enumerate(H):
                a, b = series[(ref, loss)][i], series[(m, loss)][i]
                d = (a - b).dropna()
                rows.append(losses.diebold_mariano(d, h))
            out[m][loss] = {"t": [x["t"] for x in rows], "p": [x["p"] for x in rows], "stars": [x["stars"] for x in rows]}
    return out


def sp500_tables(cfg: dict, sp: pd.Series, zero_days: list[str]) -> dict:
    H, LAB, models = cfg["forecast"]["horizons"], cfg["forecast"]["labels"], cfg["forecast"]["models"]
    oos, crisis = cfg["periods"]["out_of_sample"], cfg["periods"]["crisis"]
    r = sp.loc[:oos["end"]]
    fc = {m: _fc(slug("sp500", m, "base")) for m in models}
    fc["HIS"] = forecast.his(r, cfg["baselines"]["HIS"]["days"], oos["start"], oos["end"], H)
    fc["EWMA"] = forecast.ewma(r, cfg["baselines"]["EWMA"]["lambda"], cfg["baselines"]["EWMA"]["init_days"],
                               oos["start"], oos["end"], H)
    full, series = evaluate_set(r, fc, cfg, oos["start"], oos["end"])
    fall, fseries = evaluate_set(r, fc, cfg, crisis["start"], crisis["end"])
    fall_target, _ = evaluate_set(r, {"TARCH": fc["TARCH"]}, cfg, crisis["start"], crisis["end"], "target")
    dm = dm_against(series, "GARCH", [m for m in fc if m != "GARCH"], H)
    dm_fall = dm_against(fseries, "GARCH", [m for m in fc if m != "GARCH"], H)

    # estimation strategies (appendix Tables 1-5): gain over base and a one-sided test against base
    strat = {}
    for m in models:
        strat[m] = {}
        base_ls = series[(m, "QL")]
        for s_name, spec in cfg["strategies"].items():
            if not isinstance(spec, dict) or s_name == "base":
                continue
            f = _fc(slug("sp500", m, s_name))
            ls = [losses.loss_series(r, f, h, oos["start"], oos["end"]) for h in H]
            ql_ = [float(s.mean()) for s in ls]
            tests = [losses.diebold_mariano((b - a).dropna(), h) for a, b, h in zip(ls, base_ls, H)]
            strat[m][s_name] = {"QL": ql_, "gain": [losses.pct_gain(b, a) for b, a in zip(full["QL"][m], ql_)],
                                "p": [t["p"] for t in tests], "stars": [t["stars"] for t in tests]}

    # weekly TARCH estimates (appendix Figure 1)
    p = _params(slug("sp500", "TARCH", "base"))
    pers = p["alpha[1]"] + p["gamma[1]"] / 2 + p["beta[1]"]
    path = {"n_refits": int(len(p)), "first": str(p.index[0].date()), "last": str(p.index[-1].date()),
            **{k: {"start": float(p[k].iloc[0]), "end": float(p[k].iloc[-1]), "min": float(p[k].min()), "max": float(p[k].max())}
               for k in p.columns if k not in ("loglik", "cold_start", "restart_gain")},
            "cold_starts": int(p["cold_start"].sum()),
            "persistence": {"min": float(pers.min()), "max": float(pers.max()), "start": float(pers.iloc[0]), "end": float(pers.iloc[-1])}}
    # how much do the rebuilt zero-return days move Table 2? (score with those days left out instead)
    sens = {}
    if zero_days:
        keep = ~r.index.isin(pd.to_datetime(zero_days))
        r_drop = r.where(keep, 0.0)       # a zero proxy is dropped from scoring
        for m in models:
            sens[m] = _lst(losses.average(r_drop, fc[m], H, LAB, oos["start"], oos["end"]))
    yearly = {}
    for m in ("GARCH", "TARCH"):
        s = series[(m, "QL")][0]
        yearly[m] = {str(y): float(v) for y, v in s.groupby(s.index.year).mean().items()}
    return {"full": full, "fall": fall, "fall_target": fall_target, "dm": dm, "dm_fall": dm_fall,
            "strategies": strat, "tarch_path": path, "zero_day_sensitivity": sens, "yearly_1d": yearly}, fc, series


# ---------------------------------------------------------------- panels (Table 4, appendix Tables 8 and 10)

def panel_tables(cfg: dict, pans: dict) -> dict:
    H, LAB, models = cfg["forecast"]["horizons"], cfg["forecast"]["labels"], cfg["forecast"]["models"]
    oos, crisis = cfg["periods"]["out_of_sample"], cfg["periods"]["crisis"]
    out = {}
    for p in PANELS:
        full = {m: [] for m in models}
        fall = {m: [] for m in models}
        diffs = {m: {h: [] for h in H} for m in models if m != "GARCH"}
        per_asset, zeros, days = {}, 0, 0
        shift = {"as made": [], "one day late": [], "one day early": []}
        for name, r in pans[p].items():
            ls_by_model = {}
            for m in models:
                f = _fc(slug(p, name, m, "base"))
                ls = [losses.loss_series(r, f, h, oos["start"], oos["end"]) for h in H]
                ls_by_model[m] = ls
                full[m].append([float(s.mean()) for s in ls])
                fall[m].append(_lst(losses.average(r, f, H, LAB, crisis["start"], crisis["end"])))
                if m == "TARCH":
                    per_asset[name] = float(ls[0].mean())
                    for lab, ff in zip(shift, (f, f.shift(1), f.shift(-1))):
                        shift[lab].append(float(losses.loss_series(r, ff, 1, oos["start"], oos["end"]).mean()))
            for m in diffs:
                for i, h in enumerate(H):
                    diffs[m][h].append((ls_by_model["GARCH"][i] - ls_by_model[m][i]).rename(name))
            rr = r.loc[oos["start"]:oos["end"]]
            zeros += int((rr == 0).sum())
            days += int(len(rr))
        arr = {m: np.array(v) for m, v in full.items()}             # assets x horizons
        win = {m: [] for m in models}
        for i in range(len(H)):
            stack = np.column_stack([arr[m][:, i] for m in models])
            best = np.argmin(stack, axis=1)
            for j, m in enumerate(models):
                win[m].append(float(100 * np.mean(best == j)))
        dm = {}
        for m, byh in diffs.items():
            tests = [losses.diebold_mariano(pd.concat(byh[h], axis=1).mean(axis=1), h) for h in H]
            dm[m] = {"t": [t["t"] for t in tests], "p": [t["p"] for t in tests], "stars": [t["stars"] for t in tests]}
        out[p] = {"full": {m: _lst(arr[m].mean(axis=0)) for m in models},
                  "fall": {m: _lst(np.array(fall[m]).mean(axis=0)) for m in models},
                  "win": win, "dm": dm, "per_asset_tarch_1d": per_asset, "n_assets": len(pans[p]),
                  "zero_days": zeros, "asset_days": days, "shift_test_1d": {k: float(np.mean(v)) for k, v in shift.items()}}
    return out


# ---------------------------------------------------------------- Tables 5 and 6

def insample_tables(cfg: dict, mkt: pd.Series, sims: pd.DataFrame | None) -> dict:
    H, LAB = cfg["forecast"]["horizons"], cfg["forecast"]["labels"]
    ins = cfg["in_sample"]
    out = {"n_obs": int(len(mkt)), "zero_days": int((mkt == 0).sum())}
    crisis = tuple(ins["windows"]["crisis"])
    for dist in ("normal", "t"):
        res = insample.fit_tarch(mkt, dist)
        paths = insample.insample_paths(mkt, res.params, res.conditional_volatility.to_numpy() ** 2, H)
        L = insample.daily_losses(mkt, paths, LAB)
        t5 = insample.table5(L, ins["windows"])
        hist, crisis_loss, n_crisis, _ = insample.historical_exceedance(L, crisis)
        out[dist] = {"params": {k: float(v) for k, v in res.params.items()},
                     "persistence": float(res.params["alpha[1]"] + res.params["gamma[1]"] / 2 + res.params["beta[1]"]),
                     "table5": {k: _lst(t5.loc[k]) for k in t5.index}, "historical": _lst(hist),
                     "crisis_loss": _lst(crisis_loss), "n_crisis": int(n_crisis)}
    if sims is not None:
        prim = out[ins["primary_dist"]]
        c = np.array(prim["crisis_loss"])
        share = (sims.to_numpy() >= c).mean(axis=0)
        out["simulated"] = _lst(100 * share)
        out["simulated_se"] = _lst(100 * np.sqrt(share * (1 - share) / len(sims)))
        out["n_simulations"] = int(len(sims))
        out["sim_quantiles"] = {str(q): _lst(sims.quantile(q)) for q in (0.5, 0.95, 0.99)}
    return out


# ---------------------------------------------------------------- after the paper

def extension_tables(cfg: dict, sp: pd.Series) -> dict:
    H, LAB, models = cfg["forecast"]["horizons"], cfg["forecast"]["labels"], cfg["forecast"]["models"]
    ext, cov = cfg["periods"]["extension"], cfg["periods"]["covid"]
    end = sp.index[-1] if ext["end"] == "latest" else pd.Timestamp(ext["end"])
    fc = {m: _fc(slug("sp500ext", m, "base")) for m in models}
    fc["HIS"] = forecast.his(sp, cfg["baselines"]["HIS"]["days"], ext["start"], end, H)
    fc["EWMA"] = forecast.ewma(sp, cfg["baselines"]["EWMA"]["lambda"], cfg["baselines"]["EWMA"]["init_days"], ext["start"], end, H)
    full, series = evaluate_set(sp, fc, cfg, ext["start"], end)
    covid, _ = evaluate_set(sp, fc, cfg, cov["start"], cov["end"], cov["dating"])
    dm = dm_against(series, "GARCH", [m for m in fc if m != "GARCH"], H)
    yearly = {}
    for m in ("GARCH", "TARCH"):
        s = series[(m, "QL")][0]
        yearly[m] = {str(y): float(v) for y, v in s.groupby(s.index.year).mean().items()}
    return {"end": str(end.date()), "full": full, "covid": covid, "dm": dm, "yearly_1d": yearly}


# ---------------------------------------------------------------- the paper's numbers in the same shape, and scoring

def paper_view(t: dict) -> dict:
    a6, a7, a8, a10 = t["appendix_table6"], t["appendix_table7"], t["appendix_table8"], t["appendix_table10"]
    strat_map = {"student_t": "student_t", "window_4y": "medium_window", "window_8y": "long_window",
                 "update_monthly": "monthly_update", "update_daily": "daily_update"}
    st = t["appendix_strategies"]
    return {
        "full": {m: t["table2"]["r2"][m] for m in t["models"]} | {"HIS": a6["ql_r2"]["HIS"]},
        "stars": a6["ql_r2_stars"],
        "fall": a7["ql_r2"],
        "strat_gain": {m: {s: st[m][k] for s, k in strat_map.items()} for m in t["models"]},
        "strat_stars": {m: {s: st[m][k + "_stars"] for s, k in strat_map.items()} for m in t["models"]},
        "panels_full": {p: a8[p] for p in PANELS},
        "panels_fall": {p: a10[p] for p in PANELS},
        "panels_stars": {p: a8[p + "_stars"] for p in PANELS},
        "t5": {"full": t["table5"]["full_1926_2008"], "crisis": t["table5"]["crisis_2008"]},
        "t6": {"historical": t["table6"]["historical"], "simulated": t["table6"]["simulated"]},
    }


def my_view(res: dict, cfg: dict) -> dict:
    sp, pan, ins = res["sp500"], res["panels"], res["in_sample"]
    prim = ins[cfg["in_sample"]["primary_dist"]]
    return {
        "full": sp["full"]["QL"],
        "stars": {m: sp["dm"][m]["QL"]["stars"] for m in ASYM},
        "fall": sp["fall"]["QL"],
        "strat_gain": {m: {s: v["gain"] for s, v in d.items()} for m, d in sp["strategies"].items()},
        "strat_stars": {m: {s: v["stars"] for s, v in d.items()} for m, d in sp["strategies"].items()},
        "panels_full": {p: pan[p]["full"] for p in PANELS},
        "panels_fall": {p: pan[p]["fall"] for p in PANELS},
        "panels_stars": {p: {m: pan[p]["dm"][m]["stars"] for m in ASYM} for p in PANELS},
        "t5": {"full": prim["table5"]["full"], "crisis": prim["table5"]["crisis"]},
        "t6": {"historical": prim["historical"], "simulated": ins.get("simulated", [np.nan] * 5)},
    }


def ext_view(res: dict) -> dict:
    e = res["extension"]
    return {"full": e["full"]["QL"], "stars": {m: e["dm"][m]["QL"]["stars"] for m in ASYM}}


def score_claims(v: dict, which: list[str] | None = None) -> dict:
    five = ["GARCH"] + ASYM
    sig5 = lambda s: s.count("*") >= 2  # noqa: E731
    sig10 = lambda s: s.count("*") >= 1  # noqa: E731
    f = v["full"]
    c = {}
    c["c1"] = lambda: all(f[m][0] < f["GARCH"][0] and sig5(v["stars"][m][0]) for m in ASYM)
    c["c2"] = lambda: min(five, key=lambda m: f[m][0]) == "TARCH"
    c["c3"] = lambda: all(all(b > a for a, b in zip(f[m], f[m][1:])) for m in five)
    c["c4"] = lambda: not sig10(v["stars"]["TARCH"][4])
    c["c5"] = lambda: all(f[m][0] < f["HIS"][0] for m in five)
    c["c6"] = lambda: v["fall"]["TARCH"][0] / f["TARCH"][0] < 1.10
    c["c7"] = lambda: 1.5 <= v["fall"]["TARCH"][4] / f["TARCH"][4] <= 2.5
    c["c8"] = lambda: all(min(five, key=lambda m: v["fall"][m][i]) == "TARCH" for i in range(5))
    c["c9"] = lambda: np.mean([g < 0 for m in five for s in ("window_4y", "window_8y") for g in v["strat_gain"][m][s]]) >= 0.8
    c["c10"] = lambda: all(abs(g) < 1.0 for m in five for s in ("update_daily", "update_monthly") for g in v["strat_gain"][m][s])
    c["c11"] = lambda: not any(sig10(v["strat_stars"][m]["student_t"][0]) and v["strat_gain"][m]["student_t"][0] > 0 for m in five)
    c["c12"] = lambda: sum(sig10(v["strat_stars"][m]["student_t"][4]) and v["strat_gain"][m]["student_t"][4] > 0 for m in five) >= 3
    c["c13"] = lambda: all(all(a < b for a, b in zip(v["panels_full"][p]["TARCH"], v["panels_full"][p]["GARCH"]))
                           and sig10(v["panels_stars"][p]["TARCH"][0]) for p in ("sectors", "countries"))
    c["c14"] = lambda: not any(sig10(s) for m in ASYM for s in v["panels_stars"]["fx"][m])
    c["c15"] = lambda: all(abs(v["panels_fall"][p]["TARCH"][0] / v["panels_full"][p]["TARCH"][0] - 1) < 0.10
                           and v["panels_fall"][p]["TARCH"][4] / v["panels_full"][p]["TARCH"][4] >= 1.4 for p in PANELS)
    c["c16"] = lambda: abs(v["t5"]["crisis"][0] - v["t5"]["full"][0]) <= 0.15 + 1e-9 and v["t5"]["crisis"][4] >= 1.5 * v["t5"]["full"][4]
    c["c17"] = lambda: 25 <= v["t6"]["historical"][0] <= 75 and v["t6"]["historical"][4] < 5
    c["c18"] = lambda: v["t6"]["simulated"][4] >= 1
    return {k: bool(fn()) for k, fn in c.items() if which is None or k in which}


def gap_stats(mine: dict, paper: dict, keys: list[str]) -> dict:
    d = np.array([np.array(mine[k]) - np.array(paper[k]) for k in keys])
    return {"mean_abs": float(np.abs(d).mean()), "max_abs": float(np.abs(d).max()), "mean": float(d.mean())}


def checks(res: dict, t: dict, cfg: dict) -> dict:
    tol = cfg["tolerances"]
    sp, pan, ins, e35 = res["sp500"], res["panels"], res["in_sample"], res["section35"]
    models = cfg["forecast"]["models"]
    out = {}

    def add(name, value, ok, registered, note=""):
        out[name] = {"value": value, "pass": bool(ok), "registered": registered, "note": note}

    g2 = gap_stats(sp["full"]["QL"], t["table2"]["r2"], models)
    add("table2_ql_mean_abs", g2["mean_abs"], g2["mean_abs"] <= tol["table2_ql_mean_abs"], "seen")
    add("table2_ql_max_abs", g2["max_abs"], g2["max_abs"] <= tol["table2_ql_max_abs"], "seen")
    mine_rank = sorted(models, key=lambda m: sp["full"]["QL"][m][0])
    pap_rank = sorted(models, key=lambda m: t["table2"]["r2"][m][0])
    add("table2_rank_1d_identical", " > ".join(mine_rank), mine_rank == pap_rank, "seen")
    his = np.abs(np.array(sp["full"]["QL"]["HIS"]) - np.array(t["appendix_table6"]["ql_r2"]["HIS"])).mean()
    add("appx6_his_ql_mean_abs", float(his), his <= tol["appx6_his_ql_mean_abs"], "blind")
    rel = np.mean([abs(a / b - 1) for m in models + ["HIS"]
                   for a, b in zip(sp["full"]["MSE"][m], t["appendix_table6"]["mse_r2"][m])])
    add("appx6_mse_mean_rel", float(rel), rel <= tol["appx6_mse_mean_rel"], "blind")
    f3 = np.abs(np.array(sp["fall"]["QL"]["TARCH"]) - np.array(t["table3"]["fall_r2"])).mean()
    add("table3_fall_mean_abs", float(f3), f3 <= tol["table3_fall_mean_abs"], "seen")
    g7 = gap_stats(sp["fall"]["QL"], t["appendix_table7"]["ql_r2"], models + ["HIS"])
    add("appx7_fall_ql_mean_abs", g7["mean_abs"], g7["mean_abs"] <= tol["appx7_fall_ql_mean_abs"], "blind")
    g4 = np.mean([abs(a - b) for p in PANELS for k in ("full", "fall")
                  for a, b in zip(pan[p][k]["TARCH"], t["table4"][k][p])])
    add("table4_mean_abs", float(g4), g4 <= tol["table4_mean_abs"], "seen", "expected to fail (October)")
    agree, n = 0, 0
    for p in PANELS:
        for m in ASYM:
            for i in range(5):
                ps = np.sign(t["appendix_table8"][p][m][i] - t["appendix_table8"][p]["GARCH"][i])
                if ps == 0:
                    continue
                n += 1
                agree += int(np.sign(pan[p]["full"][m][i] - pan[p]["full"]["GARCH"][i]) == ps)
    add("appx8_sign_agreement", agree / n, agree / n >= tol["appx8_sign_agreement"], "blind")
    prim = ins[cfg["in_sample"]["primary_dist"]]
    g5 = np.mean([abs(a - b) for k, kt in (("full", "full_1926_2008"), ("calm", "calm_2003_2008aug"), ("crisis", "crisis_2008"))
                  for a, b in zip(prim["table5"][k], t["table5"][kt])])
    add("table5_mean_abs", float(g5), g5 <= tol["table5_mean_abs"], "seen")
    h6 = np.abs(np.array(prim["historical"]) - np.array(t["table6"]["historical"])).mean()
    add("table6_historical_mean_abs_pp", float(h6), h6 <= tol["table6_mean_abs_pp"], "seen")
    if "simulated" in ins:
        s6 = np.abs(np.array(ins["simulated"]) - np.array(t["table6"]["simulated"])).mean()
        add("table6_simulated_mean_abs_pp", float(s6), s6 <= tol["table6_mean_abs_pp"], "seen")
    x = e35["table2"]
    xs = max(abs(x[k] - t["section35"][k]) for k in ("x_garch_under", "x_garch_over", "x_tarch_under", "x_tarch_over"))
    add("section35_x_abs", float(xs), xs <= tol["section35_x_abs"], "blind")
    pv = paper_view(t)
    cells = [(m, s, i) for m in models for s in ("window_4y", "window_8y") for i in range(5)]
    sa = np.mean([np.sign(sp["strategies"][m][s]["gain"][i]) == np.sign(pv["strat_gain"][m][s][i]) for m, s, i in cells])
    add("strategy_window_sign_agreement", float(sa), sa >= tol["strategy_window_sign_agreement"], "blind")
    mx = max(abs(g) for m in models for s in ("update_daily", "update_monthly") for g in sp["strategies"][m][s]["gain"])
    add("strategy_update_max_abs_pct", float(mx), mx < tol["strategy_update_max_abs_pct"], "blind")
    path = sp["tarch_path"]
    add("parameter_path_alpha_declines", path["alpha[1]"]["end"] - path["alpha[1]"]["start"],
        path["alpha[1]"]["end"] < path["alpha[1]"]["start"], "blind")
    lo, hi = tol["parameter_path_persistence"]
    add("parameter_path_persistence", f"{path['persistence']['min']:.4f} to {path['persistence']['max']:.4f}",
        lo <= path["persistence"]["min"] and path["persistence"]["max"] <= hi, "blind")
    return out


def section35(cfg: dict, sp: pd.Series) -> dict:
    e = cfg["economics"]
    out = {k: economics.translate(v["GARCH"], v["TARCH"], e["true_vol"], e["var_level"], e["bs"])
           for k, v in e["losses_to_translate"].items()}
    s = sp.loc[:"2008-12-31"]
    out["sp500_daily_vol_1990_2008"] = float(s.std() / 100)
    v = e["losses_to_translate"]["table2"]
    # QL depends on x/s only, so the percentage reductions do not depend on the true volatility chosen
    out["table2_own_vol"] = economics.translate(v["GARCH"], v["TARCH"], out["sp500_daily_vol_1990_2008"], e["var_level"], e["bs"])
    return out


def fit_summary(material: float = 1.0) -> dict:
    """How often each model kept the estimate from the textbook restart, over every cached run, and how often that
    estimate was materially better: a log-likelihood more than `material` above the warm-started fit's."""
    out = {}
    for f in sorted(forecast.CACHE.glob("*_params.parquet")):
        p = pd.read_parquet(f)
        m = next(k for k in ("APARCH", "EGARCH", "NGARCH", "TARCH", "GARCH") if f"_{k}_" in f.name)
        d = out.setdefault(m, {"refits": 0, "cold_starts": 0, "material": 0, "runs": 0})
        d["refits"] += int(len(p))
        d["cold_starts"] += int(p["cold_start"].sum())
        gain, restarted = p["restart_gain"], p["cold_start"] > 0
        d["material"] += int((restarted & ((gain > material) | gain.isna())).sum())   # no gain: the warm fit failed
        d["runs"] += 1
    for d in out.values():
        d["share"] = d["cold_starts"] / d["refits"]
        d["material_share"] = d["material"] / d["refits"]
    return out


def spike_table() -> pd.DataFrame:
    """Each run's largest one-day forecast, against its own median and against the largest forecast of the other
    models on the same series and strategy. A volatile market makes every model spike; a runaway fit makes one."""
    rows = []
    for f in sorted(forecast.CACHE.glob("*.parquet")):
        if f.name.endswith("_params.parquet") or f.name.startswith("table6"):
            continue
        m = next(k for k in ("APARCH", "EGARCH", "NGARCH", "TARCH", "GARCH") if f"_{k}_" in f.name)
        h1 = pd.read_parquet(f, columns=["h1"])["h1"]
        rows.append({"run": f.stem, "series": f.stem.replace(f"_{m}_", "_"), "model": m,
                     "max": float(h1.max()), "max / median": float(h1.max() / h1.median())})
    t = pd.DataFrame(rows)
    t["max / other models' max"] = [r["max"] / t[(t.series == r.series) & (t.model != r.model)]["max"].median()
                                    for _, r in t.iterrows()]
    return t.set_index("run").drop(columns="series").sort_values("max / other models' max", ascending=False)


def forecast_spikes(limit: float = 10.0) -> dict:
    """Summary of spike_table: runs whose largest forecast is more than `limit` times the other models' on the same
    series, and the largest spikes relative to a run's own median."""
    t = spike_table()
    own = t["max / median"].sort_values(ascending=False)
    flagged = t[t["max / other models' max"] > limit]
    return {"n_runs": int(len(t)), "limit": limit, "n_flagged": int(len(flagged)),
            "flagged": {k: float(v) for k, v in flagged["max / other models' max"].items()},
            "top_own_run": str(own.index[0]), "top_own": float(own.iloc[0]),
            "n_own_over_100": int((own > 100).sum())}
