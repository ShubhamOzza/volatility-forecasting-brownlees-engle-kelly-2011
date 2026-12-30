"""Every forecasting run of the replication, as independent jobs that can run in parallel.

    S&P 500, 2001-2008:   5 models x 6 estimation strategies          (Table 2, appendix Tables 1-7)
    S&P 500, 2009-end:    5 models, base strategy                     (after the paper)
    Panels, 2001-2008:    33 assets x 5 models, base strategy         (Table 4, appendix Tables 8 and 10)
    Market, 1926-2008:    5,000 TARCH-t simulations                   (Table 6)
"""
from __future__ import annotations

import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import data, forecast, insample
from .config import ROOT, load_config


def slug(*parts: str) -> str:
    return "_".join(str(p).replace(" ", "-") for p in parts)


def forecast_jobs(cfg: dict, sp: pd.Series, panels: dict) -> list[tuple]:
    fc, per = cfg["forecast"], cfg["periods"]
    oos, ext = per["out_of_sample"], per["extension"]
    sp_oos = sp.loc[:oos["end"]]
    end = sp.index[-1] if ext["end"] == "latest" else ext["end"]
    jobs = []
    for s_name, strat in cfg["strategies"].items():
        if not isinstance(strat, dict):
            continue
        for m in fc["models"]:
            jobs.append((slug("sp500", m, s_name), sp_oos, m, strat, oos["start"], oos["end"]))
    for m in fc["models"]:
        jobs.append((slug("sp500ext", m, "base"), sp, m, cfg["strategies"]["base"], ext["start"], end))
    for p, series in panels.items():
        for name, r in series.items():
            for m in fc["models"]:
                jobs.append((slug(p, name, m, "base"), r, m, cfg["strategies"]["base"], oos["start"], oos["end"]))
    return jobs


def _run(job) -> str:
    warnings.filterwarnings("ignore")
    name, r, m, strat, a, b = job
    cfg = load_config()
    forecast.load_or_run(name, r, m, strat, a, b, cfg["forecast"]["horizons"], cfg["forecast"]["simulation_paths"],
                         cfg["forecast"]["seed"])
    return name


def run_forecasts(cfg: dict, sp: pd.Series, panels: dict, n_jobs: int) -> list[str]:
    jobs = [j for j in forecast_jobs(cfg, sp, panels) if not forecast.cache_paths(j[0])[0].exists()]
    # the slow ones first (daily refits, simulated multi-step forecasts) so the pool stays busy
    jobs.sort(key=lambda j: (j[3]["update"] != "daily", j[2] not in ("APARCH", "EGARCH")))
    if not jobs:
        return []
    with ProcessPoolExecutor(n_jobs) as ex:
        return list(ex.map(_run, jobs, chunksize=1))


def run_simulations(cfg: dict, n_obs: int, n_crisis: int, params: list[float], n_jobs: int) -> pd.DataFrame:
    """The 5,000 simulated 82-year histories of Table 6, cached in data/forecasts/table6_simulations.parquet."""
    path = forecast.CACHE / "table6_simulations.parquet"
    if path.exists():
        return pd.read_parquet(path)
    ins = cfg["in_sample"]
    hz = cfg["forecast"]["horizons"]
    args = [(ins["seed"] + s, n_obs, n_crisis, params, hz) for s in range(ins["simulations"])]
    with ProcessPoolExecutor(n_jobs) as ex:
        out = list(ex.map(insample.one_simulation, args, chunksize=25))
    sims = pd.DataFrame(out, columns=cfg["forecast"]["labels"])
    forecast.CACHE.mkdir(parents=True, exist_ok=True)
    sims.to_parquet(path)
    return sims


def main():
    warnings.filterwarnings("ignore")
    cfg = load_config()
    sp, _ = data.sp500(cfg)
    pans = data.panels(cfg)
    n = min(cfg["compute"]["n_jobs"], os.cpu_count() or 1)
    import time
    t0 = time.time()
    done = run_forecasts(cfg, sp, pans, n)
    print(f"{len(done)} forecast runs in {time.time() - t0:.0f}s")
    mkt, _ = data.market_1926(cfg)
    res = insample.fit_tarch(mkt, "t")
    p = res.params
    crisis = cfg["in_sample"]["windows"]["crisis"]
    n_crisis = int(((mkt.loc[crisis[0]:crisis[1]]) != 0).sum())
    t0 = time.time()
    run_simulations(cfg, len(mkt), n_crisis, [float(p[k]) for k in ("omega", "alpha[1]", "gamma[1]", "beta[1]", "nu")], n)
    print(f"simulations in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
