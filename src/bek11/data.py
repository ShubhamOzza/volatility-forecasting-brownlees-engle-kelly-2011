"""Downloads and return series. Every file is cached in data/ and read from there on later runs.

Sources: Yahoo Finance (S&P 500 indexes and ETFs), FRED H.10 (exchange rates), Ken French's library
(daily CRSP value-weighted market). Returns are 100 * log differences, so they are in percent.
"""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import requests

from .config import ROOT, load_config

DATA = ROOT / "data"


def _cache(name: str):
    DATA.mkdir(exist_ok=True)
    return DATA / name


def yahoo(ticker: str, start: str, end: str | None, adjusted: bool, refresh: bool = False) -> pd.Series:
    """Daily close (adjusted for splits and dividends when adjusted=True) from Yahoo, cached as data/<ticker>.csv."""
    path = _cache(f"{ticker.replace('^', '')}.csv")
    if refresh or not path.exists():
        import yfinance as yf
        raw = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
        col = "Adj Close" if adjusted else "Close"
        s = raw[col].squeeze().rename(ticker).dropna()
        s.index = pd.to_datetime(s.index).tz_localize(None)
        s.index.name = "Date"
        s.to_frame().to_csv(path)
    s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0].dropna()
    return s.loc[start:end] if end else s.loc[start:]


def fred(series: str, refresh: bool = False) -> pd.Series:
    """A FRED series as a float Series, cached as data/<id>.csv. FRED marks holidays with '.', which are dropped."""
    path = _cache(f"{series}.csv")
    if refresh or not path.exists():
        url = load_config()["data"]["fred_url"] + series
        path.write_text(requests.get(url, timeout=60).text, encoding="utf-8")
    s = pd.read_csv(path, index_col=0, parse_dates=True, na_values=".").iloc[:, 0]
    return pd.to_numeric(s, errors="coerce").dropna()


def log_returns(price: pd.Series) -> pd.Series:
    return (100 * np.log(price).diff()).dropna()


def sp500(cfg: dict | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """S&P 500 total-return log returns from the first return in 1990 to the end of the data.

    QL takes the log of the squared return, so a day on which the total-return index did not move would score an
    infinite loss. Those are stale prints, not flat markets: each one is rebuilt as the price index's return plus
    that month's average daily dividend accrual (total return minus price return). Returns the series and a table
    of the rebuilt days.
    """
    cfg = cfg or load_config()
    d = cfg["data"]["sp500"]
    refresh = cfg["data"]["refresh"]
    tr = yahoo(d["total_return"], d["download_start"], None, adjusted=False, refresh=refresh)
    px = yahoo(d["price"], d["download_start"], None, adjusted=False, refresh=refresh)
    r_tr = log_returns(tr)
    r_px = log_returns(px).reindex(r_tr.index)
    accrual = (r_tr - r_px).groupby(r_tr.index.to_period("M")).transform("mean")
    zero = r_tr == 0
    fixed = pd.DataFrame({"price_return": r_px[zero], "accrual": accrual[zero], "rebuilt": (r_px + accrual)[zero]})
    r = r_tr.copy()
    if d["zero_returns"] == "rebuild":
        r[zero] = r_px[zero] + accrual[zero]
    r = r.loc[d["first_return"]:]
    fixed = fixed.loc[d["first_return"]:]
    return r.rename("SP500"), fixed


def fx_panel(cfg: dict | None = None) -> dict[str, pd.Series]:
    """Ten dollar exchange rates as log returns on the dollar price of one unit of foreign currency."""
    cfg = cfg or load_config()
    out = {}
    for name, spec in cfg["data"]["fx"].items():
        s = fred(spec["id"], cfg["data"]["refresh"])
        if spec["quote"] == "invert":
            s = 1.0 / s
        out[name] = log_returns(s)
    return out


def etf_panel(group: str, cfg: dict | None = None) -> dict[str, pd.Series]:
    """Sector or country ETF log returns from Yahoo adjusted closes."""
    cfg = cfg or load_config()
    w = cfg["data"]["etf_download"]
    return {name: log_returns(yahoo(tk, w["start"], w["end"], adjusted=True, refresh=cfg["data"]["refresh"]))
            for name, tk in cfg["data"][group].items()}


def panels(cfg: dict | None = None) -> dict[str, dict[str, pd.Series]]:
    """The three panels of Table 1, each series cut to start on the panel's begin date and end in 2008."""
    cfg = cfg or load_config()
    begin = cfg["data"]["panel_begin"]
    raw = {"fx": fx_panel(cfg), "sectors": etf_panel("sectors", cfg), "countries": etf_panel("countries", cfg)}
    return {p: {k: v.loc[begin[p]:cfg["periods"]["out_of_sample"]["end"]] for k, v in series.items()}
            for p, series in raw.items()}


def market_1926(cfg: dict | None = None) -> tuple[pd.Series, str]:
    """Daily CRSP value-weighted market log return (Mkt-RF + RF) from Ken French's library, and the file's vintage line."""
    cfg = cfg or load_config()
    url = cfg["data"]["market_1926"]["url"]
    path = _cache(url.rsplit("/", 1)[1])
    if cfg["data"]["refresh"] or not path.exists():
        path.write_bytes(requests.get(url, timeout=120).content)
    with zipfile.ZipFile(path) as z:
        text = z.read(z.namelist()[0]).decode("latin1")
    lines = text.splitlines()
    vintage = next((ln.strip() for ln in lines[:6] if "CRSP" in ln), "")
    head = next(i for i, ln in enumerate(lines) if ln.startswith(","))
    rows = [ln for ln in lines[head + 1:] if ln.split(",")[0].strip().isdigit() and len(ln.split(",")[0].strip()) == 8]
    df = pd.read_csv(io.StringIO(lines[head] + "\n" + "\n".join(rows)), index_col=0)
    df.index = pd.to_datetime(df.index.astype(str), format="%Y%m%d")
    df.columns = [c.strip() for c in df.columns]
    a, b = cfg["periods"]["in_sample"]["start"], cfg["periods"]["in_sample"]["end"]
    mkt = 100 * np.log1p((df["Mkt-RF"] + df["RF"]) / 100)
    return mkt.loc[a:b].rename("MKT"), vintage


def describe(series: dict[str, pd.Series]) -> dict:
    """First and last date and length of each series, recorded in results.json as the data vintage."""
    return {k: {"first": str(v.index[0].date()), "last": str(v.index[-1].date()), "n": int(len(v))} for k, v in series.items()}
