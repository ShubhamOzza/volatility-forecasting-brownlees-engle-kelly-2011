import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from bek11 import economics, forecast, insample, losses, models
from bek11.config import ROOT, load_config, load_targets

PY = sys.executable
RESULTS = ROOT / "reports" / "results.json"
need_results = pytest.mark.skipif(not RESULTS.exists(), reason="run python -m bek11.run_all first")


def garch_series(n=3000, w=0.02, a=0.05, g=0.10, b=0.88, seed=0):
    """Synthetic TARCH returns: unit tests of the maths only, never used as results."""
    z = np.random.default_rng(seed).standard_normal(n)
    r = insample.simulate_tarch(z, w, a, g, b)
    return pd.Series(r, index=pd.bdate_range("2000-01-03", periods=n))


# ---------- the loss function
def test_ql_zero_at_truth_positive_elsewhere_and_scale_free():
    assert losses.ql(2.0, 2.0) == 0
    assert losses.ql(1.0, 2.0) > 0 and losses.ql(3.0, 2.0) > 0
    assert np.isclose(losses.ql(1.0, 2.0), losses.ql(10.0, 20.0))


def test_perfect_forecast_floor_matches_simulation():
    rng = np.random.default_rng(1)
    z2 = rng.standard_normal(2_000_000) ** 2
    assert abs(np.mean(losses.ql(z2, 1.0)) - losses.perfect_forecast_floor_normal()) < 0.005
    nu = 6.0
    zt = rng.standard_t(nu, 2_000_000) * np.sqrt((nu - 2) / nu)
    assert abs(np.mean(losses.ql(zt ** 2, 1.0)) - losses.perfect_forecast_floor_t(nu)) < 0.01


def test_diebold_mariano_detects_a_real_gain_and_not_a_fake_one():
    rng = np.random.default_rng(2)
    noise = pd.Series(rng.standard_normal(2000))
    assert losses.diebold_mariano(noise + 0.2, 1)["p"] < 0.01
    assert losses.diebold_mariano(noise - 0.2, 1)["p"] > 0.99
    assert losses.dm_lag(22, 2000) == 21 + 7


# ---------- the walk-forward engine
def test_origins_and_weekly_refits():
    r = garch_series(400)
    first, last = forecast.origin_range(r.index, r.index[100], r.index[300])
    assert first == 99 and last == 299
    refits = forecast.refit_positions(r.index, first, last, "weekly")
    assert refits[0] == first
    assert all(r.index[p].dayofweek == 4 for p in refits[1:])          # business days: weeks end on Friday
    assert forecast.refit_positions(r.index, first, last, "daily") == list(range(first, last + 1))


def test_no_look_ahead():
    r = garch_series(900)
    strat = {"window": "expanding", "update": "weekly", "dist": "normal"}
    a, b = r.index[600], r.index[880]
    f1, _ = forecast.walk_forward(r, "TARCH", strat, a, b, [1, 5])
    r2 = r.copy()
    r2.iloc[700:] *= 3.0                                               # change everything from day 700 on
    f2, _ = forecast.walk_forward(r2, "TARCH", strat, a, b, [1, 5])
    before = f1.index < r.index[700]
    refit_before = f1.index < r.index[700 - 5]                         # origins whose refit and data both precede day 700
    assert np.allclose(f1[refit_before], f2[refit_before])
    assert not np.allclose(f1[~before], f2[~before])


def test_garch_multi_step_is_tsay_3_17():
    r = garch_series(1500).to_numpy()
    p = models.fit("GARCH", r)
    v = models.forecast("GARCH", r, p, len(r) - 1)[0]
    w, a, b = p
    manual = [v[0]]
    for _ in range(21):
        manual.append(w + (a + b) * manual[-1])
    assert np.allclose(v, manual)


def test_ngarch_forecast_recursion_and_fit():
    rng = np.random.default_rng(3)
    w, a, b, g = 0.02, 0.06, 0.90, -0.5
    n = 6000
    x, h = np.empty(n), w / (1 - a - b) + a * g ** 2 / (1 - a - b)
    for t in range(n):
        x[t] = np.sqrt(h) * rng.standard_normal()
        h = w + a * (x[t] + g) ** 2 + b * h
    p = models.ngarch_fit(x)
    assert abs(p[1] - a) < 0.03 and abs(p[2] - b) < 0.04 and abs(p[3] - g) < 0.25
    f = models.ngarch_forecast(x, np.array([w, a, b, g]), len(x) - 1)[0]
    assert np.isclose(f[1], w + a * g ** 2 + (a + b) * f[0])


def test_his_is_the_mean_of_the_last_60_squares():
    r = garch_series(300)
    f = forecast.his(r, 60, r.index[100], r.index[200], [1, 22])
    o = r.index.get_loc(f.index[0])
    assert np.isclose(f.iloc[0, 0], np.mean(r.iloc[o - 59:o + 1] ** 2))
    assert np.allclose(f["h1"], f["h22"])


def test_origin_dating_drops_forecasts_made_before_the_window():
    r = garch_series(300)
    f = forecast.his(r, 20, r.index[50], r.index[299], [1, 5])
    a, b = r.index[100], r.index[150]
    s_origin = losses.loss_series(r, f, 5, a, b, "origin")
    s_target = losses.loss_series(r, f, 5, a, b, "target")
    assert len(s_target) == 51 and len(s_origin) == 51 - 4


# ---------- Tables 5 and 6 machinery
def test_simulated_tarch_has_the_unconditional_variance():
    w, a, g, b = 0.02, 0.05, 0.10, 0.88
    z = np.random.default_rng(4).standard_normal(400_000)
    r = insample.simulate_tarch(z, w, a, g, b)
    assert abs(r.var() / (w / (1 - a - g / 2 - b)) - 1) < 0.05


def test_insample_paths_iterate_the_recursion():
    r = garch_series(200)
    params = pd.Series({"omega": 0.02, "alpha[1]": 0.05, "gamma[1]": 0.10, "beta[1]": 0.88})
    h1 = np.linspace(1, 2, 200)
    p = insample.insample_paths(r, params, h1, [1, 3])
    rho = 0.05 + 0.05 + 0.88
    assert np.isclose(p["h3"].iloc[10], 0.02 + rho * (0.02 + rho * h1[8]))


# ---------- Section 3.5 and the paper's numbers
def test_section35_reproduces_the_paper_from_table2():
    t = load_targets()["section35"]
    out = economics.translate(0.273, 0.243, t["true_vol"], 0.01, load_config()["economics"]["bs"])
    assert round(out["x_garch_under"], 4) == t["x_garch_under"] and round(out["x_garch_over"], 4) == t["x_garch_over"]
    assert round(out["vol_reduction_under"], 1) == t["vol_error_reduction_low_pct"]
    assert round(out["vol_reduction_over"], 1) == t["vol_error_reduction_high_pct"]


def test_targets_are_complete():
    t = load_targets()
    for m in t["models"]:
        assert len(t["table2"]["r2"][m]) == 5 and len(t["appendix_table6"]["mse_r2"][m]) == 5
        for k in ("base", "student_t", "medium_window", "long_window", "monthly_update", "daily_update"):
            assert len(t["appendix_strategies"][m][k]) == 5
        for p in ("fx", "sectors", "countries"):
            assert len(t["appendix_table8"][p][m]) == 5 and len(t["appendix_table10"][p][m]) == 5


# ---------- the documents follow the results
@need_results
def test_results_cover_every_claim_and_check():
    r = json.loads(RESULTS.read_text(encoding="utf-8"))
    cfg = load_config()
    assert set(r["claims"]["mine"]) == set(cfg["claims"]) == set(r["claims"]["paper"])
    assert set(r["claims"]["extension"]) == set(cfg["extension_claims"])
    assert r["in_sample"]["n_simulations"] == cfg["in_sample"]["simulations"]


@need_results
def test_readme_and_docs_are_rendered_from_results():
    out = subprocess.run([PY, str(ROOT / "tools" / "render.py"), "--check"], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout


@need_results
def test_notebook_text_in_sync_with_results():
    out = subprocess.run([PY, str(ROOT / "tools" / "make_notebook.py"), "--check"], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout
