"""Figures for the notebook, README and project page. Static PNGs in the shared style (vizstyle.py).

Colour carries one meaning per figure: blue is always my result and orange the paper's, except where a figure
compares models, where blue is GARCH and orange TARCH.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import forecast, vizstyle  # noqa: E402
from .config import ROOT  # noqa: E402
from .jobs import slug  # noqa: E402

FIG = ROOT / "figures"
MINE, PAPER = vizstyle.SERIES[0], vizstyle.SERIES[1]
DIVERGE = LinearSegmentedColormap.from_list("div", [vizstyle.SERIES[1], "#f2f2f2", vizstyle.SERIES[0]])


def _save(fig, name: str) -> str:
    FIG.mkdir(exist_ok=True)
    p = FIG / f"{name}.png"
    fig.savefig(p)
    plt.close(fig)
    return str(p.relative_to(ROOT)).replace("\\", "/")


def tarch_forecasts(sp: pd.Series, start: str, end: str) -> str:
    """Paper Figure 1, with |r| in place of realized volatility: annualised one-day TARCH forecasts, 2001-2008."""
    vizstyle.apply()
    f = pd.read_parquet(forecast.CACHE / f"{slug('sp500', 'TARCH', 'base')}.parquet")["h1"]
    pos = sp.index.get_indexer(f.index) + 1
    ok = pos < len(sp)
    fc = pd.Series(np.sqrt(252 * f.to_numpy()[ok]), index=sp.index[pos[ok]]).loc[start:end]
    absr = (np.sqrt(252) * sp.abs()).loc[start:end]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(absr.index, absr, ".", ms=2.2, color=vizstyle.NEUTRAL, alpha=0.55, label="|daily return| x sqrt(252)")
    ax.plot(fc.index, fc, color=MINE, lw=1.2, label="TARCH one-day forecast, annualised")
    ax.set_ylabel("annualised volatility (%)")
    ax.set_title("S&P 500: one-day TARCH forecasts against absolute returns")
    ax.legend(loc="upper left")
    return _save(fig, "fig1_tarch_forecasts")


def table2_vs_paper(full: dict, paper: dict, models: list[str], labels: list[str]) -> str:
    vizstyle.apply()
    fig, axes = plt.subplots(1, len(models), figsize=(11, 2.9), sharey=True)
    x = np.arange(len(labels))
    for ax, m in zip(axes, models):
        ax.plot(x, paper[m], "o", mfc="white", mec=PAPER, mew=2, ms=8, label="paper", zorder=3)
        ax.plot(x, full[m], "-o", color=MINE, ms=5, lw=2, label="mine", zorder=4)
        ax.set_xticks(x, labels)
        ax.set_title(m)
    axes[0].set_ylabel("average QL loss")
    axes[0].legend(loc="upper left")
    fig.suptitle("Table 2: out-of-sample QL loss by horizon, S&P 500, 2001-2008", y=1.04, fontsize=11)
    return _save(fig, "fig2_table2_vs_paper")


def fall_vs_full(mine_full, mine_fall, pap_full, pap_fall, labels) -> str:
    vizstyle.apply()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = np.arange(len(labels))
    ax.plot(x, pap_fall, "o", mfc="white", mec=PAPER, mew=2, ms=8, label="paper")
    ax.plot(x, pap_full, "o", mfc="white", mec=PAPER, mew=2, ms=8)
    ax.plot(x, mine_fall, "-o", color=MINE, ms=5, label="mine")
    ax.plot(x, mine_full, "--o", color=MINE, ms=5)
    ax.annotate("fall 2008", (x[-1], mine_fall[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=vizstyle.INK)
    ax.annotate("2001-2008", (x[-1], mine_full[-1]), xytext=(6, -2), textcoords="offset points", va="center", color=vizstyle.INK)
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.3, len(labels) - 0.2)
    ax.set_ylabel("average QL loss, TARCH")
    ax.set_title("Table 3: the crisis hurts long horizons, not short ones")
    ax.legend(loc="upper left")
    return _save(fig, "fig3_fall2008")


def strategy_heatmap(mine: dict, paper: dict, models: list[str], strategies: list[str], names: list[str], h_index: int,
                     hlabel: str) -> str:
    vizstyle.apply()
    A = np.array([[mine[m][s][h_index] for s in strategies] for m in models])
    B = np.array([[paper[m][s][h_index] for s in strategies] for m in models])
    top = np.nanmax(np.abs(np.concatenate([A, B])))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, M, title in ((axes[0], A, "mine"), (axes[1], B, "paper (appendix Tables 1-5)")):
        ax.imshow(M, cmap=DIVERGE, vmin=-top, vmax=top, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=8.5, color=vizstyle.INK)
        ax.set_xticks(range(len(names)), [n if len(n) <= 9 else n.replace(" ", "\n", 1) for n in names], rotation=0)
        ax.set_yticks(range(len(models)), models if ax is axes[0] else [""] * len(models))
        ax.set_title(title)
        ax.grid(False)
    fig.suptitle(f"Gain over the base strategy at {hlabel}, % of QL loss (positive = better)", y=1.03, fontsize=11)
    return _save(fig, f"fig4_strategies_{hlabel}")


def tarch_parameters(paper_fig: dict) -> str:
    vizstyle.apply()
    p = pd.read_parquet(forecast.CACHE / f"{slug('sp500', 'TARCH', 'base')}_params.parquet")
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.2), sharex=True)
    spec = [("omega", "omega", paper_fig["omega_range"]), ("alpha[1]", "alpha", [paper_fig["alpha_end"], paper_fig["alpha_start"]]),
            ("gamma[1]", "gamma", paper_fig["gamma_range"]), ("beta[1]", "beta", paper_fig["beta_range"])]
    for ax, (col, name, rng) in zip(axes.ravel(), spec):
        ax.axhspan(rng[0], rng[1], color=PAPER, alpha=0.18, lw=0, label="range in the paper's Figure 1")
        ax.plot(p.index, p[col], color=MINE, lw=1.4, label="my weekly estimate")
        ax.set_title(name)
    axes[0, 0].legend(loc="upper right")
    fig.suptitle("TARCH estimates at every weekly refit, 2001-2008 (appendix Figure 1)", y=1.02, fontsize=11)
    return _save(fig, "fig5_tarch_parameters")


def exceedance(mine_hist, mine_sim, pap_hist, pap_sim, labels) -> str:
    vizstyle.apply()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    x = np.arange(len(labels))
    w = 0.38
    for ax, (mine, pap, title) in zip(axes, ((mine_hist, pap_hist, "historical, 1926 to August 2008"),
                                             (mine_sim, pap_sim, "simulated TARCH-t histories"))):
        ax.bar(x - w / 2, mine, w - 0.04, color=MINE, label="mine")
        ax.bar(x + w / 2, pap, w - 0.04, color=PAPER, label="paper")
        ax.set_xticks(x, labels)
        ax.set_title(title)
    axes[0].set_ylabel("probability of a loss at least as large (%)")
    axes[0].legend()
    fig.suptitle("Table 6: how unusual were the fall 2008 losses?", y=1.03, fontsize=11)
    return _save(fig, "fig6_exceedance")


def panel_floor(per_asset: dict, paper_avg: dict, floor_normal: float, floor_t: float, nu: float) -> str:
    vizstyle.apply()
    names = {"fx": "exchange rates", "sectors": "equity sectors", "countries": "country ETFs"}
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, p in enumerate(names):
        v = np.array(list(per_asset[p].values()))
        jitter = np.linspace(-0.18, 0.18, len(v))
        ax.plot(i + jitter, v, "o", color=MINE, ms=6, label="mine, one asset" if i == 0 else None)
        ax.plot([i - 0.3, i + 0.3], [paper_avg[p], paper_avg[p]], color=PAPER, lw=2.5, label="paper, panel average" if i == 0 else None)
    ax.axhline(floor_normal, color=vizstyle.INK_2, lw=1, ls="--")
    ax.axhline(floor_t, color=vizstyle.INK_2, lw=1, ls=":")
    ax.text(2.35, floor_normal - 0.02, "perfect forecast,\nnormal returns", va="top", fontsize=8, color=vizstyle.INK_2)
    ax.text(2.35, floor_t + 0.02, f"perfect forecast,\nt({nu:.1f}) returns", va="bottom", fontsize=8, color=vizstyle.INK_2)
    ax.set_xticks(range(3), list(names.values()))
    ax.set_xlim(-0.5, 2.95)
    ax.set_ylabel("one-day QL loss, TARCH, 2001-2008")
    ax.set_title("Table 4: my per-asset losses against the paper's panel averages")
    ax.legend(loc="upper right")
    return _save(fig, "fig7_panel_losses")


def yearly_losses(years: dict) -> str:
    vizstyle.apply()
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for m, col in (("GARCH", vizstyle.SERIES[0]), ("TARCH", vizstyle.SERIES[1])):
        s = pd.Series(years[m]).sort_index()
        ax.plot(s.index.astype(int), s.values, "-o", color=col, ms=4, label=m)
    ax.axvline(2008.5, color=vizstyle.INK_2, lw=1, ls="--")
    ax.text(2008.6, ax.get_ylim()[1], " after the paper", va="top", fontsize=8.5, color=vizstyle.INK_2)
    ax.set_ylabel("average one-day QL loss")
    ax.set_title("One-day QL loss by calendar year, S&P 500, base strategy")
    ax.legend(loc="upper left")
    return _save(fig, "fig8_yearly_losses")
