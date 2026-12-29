"""EWMA, CUSUM and Hotelling T²."""

import numpy as np
import pandas as pd
import pytest

from qualml import monitoring as mon
from qualml.evaluation import estimate_arl
from qualml.evaluation.adapters import chart_detector
from qualml.spc import imr


def test_ewma_by_hand():
    res = mon.ewma([1.0, 2.0, 3.0], lam=0.5, L=3.0, mu=0.0, sigma=1.0)
    pts = res.chart("ewma")
    assert pts["value"].tolist() == pytest.approx([0.5, 1.25, 2.125])
    # half-width = L * sqrt(lam/(2-lam) * (1 - (1-lam)^(2i)))
    half = [3 * np.sqrt(1 / 3 * (1 - 0.25**i)) for i in (1, 2, 3)]
    assert pts["ucl"].tolist() == pytest.approx(half)
    assert pts["lcl"].tolist() == pytest.approx([-h for h in half])
    assert res.limits.loc["ewma", "limits_vary"]


def test_ewma_steady_state_and_lambda_one():
    res = mon.ewma(np.zeros(5), lam=0.2, L=2.7, mu=0.0, sigma=2.0, steady_state=True)
    assert res.limits.loc["ewma", "ucl"] == pytest.approx(2.7 * 2.0 * np.sqrt(0.2 / 1.8))
    # lam = 1 is a Shewhart individuals chart
    x = [0.1, -0.4, 3.5, 0.2]
    e = mon.ewma(x, lam=1.0, L=3.0, mu=0.0, sigma=1.0)
    assert e.chart("ewma")["value"].tolist() == pytest.approx(x)
    assert e.chart("ewma")["beyond_limits"].tolist() == [False, False, True, False]


def test_ewma_estimates_sigma_from_moving_range():
    x = [10.0, 11.0, 10.0, 11.0, 10.0]
    res = mon.ewma(x)
    assert res.sigma_hat == pytest.approx(1.0 / 1.128379, abs=1e-5)
    assert "MR-bar/d2" in res.limits.loc["ewma", "method"]


def test_cusum_by_hand():
    res = mon.cusum([10.5, 11.0, 12.0, 9.0], mu=10.0, sigma=1.0, k=0.5, h=5.0)
    assert res.chart("cusum_hi")["value"].tolist() == pytest.approx([0.0, 0.5, 2.0, 0.5])
    assert res.chart("cusum_lo")["value"].tolist() == pytest.approx([0.0, 0.0, 0.0, 0.5])
    assert res.limits.loc["cusum_hi", "ucl"] == 5.0


def test_cusum_catches_a_one_sigma_shift_quickly():
    x = np.r_[np.zeros(20), np.ones(20)]
    pts = mon.cusum(x, mu=0.0, sigma=1.0, k=0.5, h=4.0).chart("cusum_hi")
    first = pts.index[pts["beyond_limits"]][0]
    # C+ grows by 0.5 per point after the shift: crosses 4 on the 9th shifted point
    assert first == 20 + 8


def _mvn(n, p=3, seed=0):
    rng = np.random.default_rng(seed)
    C = np.full((p, p), 0.6)
    np.fill_diagonal(C, 1.0)
    return rng.multivariate_normal(np.zeros(p), C, size=n)


def test_t2_matches_manual_formula_and_contributions_sum():
    X = _mvn(60)
    res = mon.hotelling_t2(X, baseline=40)
    base = X[:40]
    d = X - base.mean(axis=0)
    Sinv = np.linalg.inv(np.cov(base, rowvar=False))
    manual = np.einsum("ij,jk,ik->i", d, Sinv, d)
    assert res.chart("t2")["value"].to_numpy() == pytest.approx(manual)
    contrib = res.extras["contributions"].to_numpy()
    assert contrib.sum(axis=1) == pytest.approx(manual)


def test_t2_phase_one_and_two_limits():
    stats = pytest.importorskip("scipy.stats")
    X = _mvn(60)
    m, p, a = 40, 3, 0.0027
    res = mon.hotelling_t2(X, baseline=m, alpha=a)
    u1 = (m - 1) ** 2 / m * stats.beta.ppf(1 - a, p / 2, (m - p - 1) / 2)
    u2 = p * (m + 1) * (m - 1) / (m * (m - p)) * stats.f.ppf(1 - a, p, m - p)
    pts = res.chart("t2")
    assert pts.loc[pts["phase"] == "I", "ucl"].unique() == pytest.approx([u1])
    assert pts.loc[pts["phase"] == "II", "ucl"].unique() == pytest.approx([u2])
    assert u2 > u1


def test_t2_phase_two_false_alarm_rate_near_alpha():
    X = _mvn(200 + 40_000, seed=5)
    res = mon.hotelling_t2(X, baseline=200, alpha=0.01)
    ph2 = res.chart("t2").query("phase == 'II'")
    # F-based Phase II limits are exact on average over baselines; one baseline
    # wanders, so allow a wide band
    assert 0.004 < ph2["beyond_limits"].mean() < 0.025


def test_t2_detects_a_correlation_break_univariate_charts_miss():
    rng = np.random.default_rng(9)
    C = np.array([[1.0, 0.9], [0.9, 1.0]])
    base = rng.multivariate_normal([0, 0], C, size=300)
    # each variable stays inside +/- 2 sigma, but they now move in opposite directions
    bad = np.column_stack([np.full(20, 1.8), np.full(20, -1.8)])
    X = np.vstack([base, bad])
    t2 = mon.hotelling_t2(X, baseline=300).chart("t2").query("phase == 'II'")
    assert t2["beyond_limits"].all()
    i1 = imr(X[:, 0], baseline=300, rules="limits").chart("i").query("phase == 'II'")
    assert not i1["beyond_limits"].any()


def test_t2_dataframe_columns_and_singular_covariance():
    df = pd.DataFrame(_mvn(50), columns=["a", "b", "c"])
    res = mon.hotelling_t2(df, columns=["a", "b"])
    assert list(res.extras["contributions"].columns) == ["a", "b"]
    df["d"] = df["a"] * 2
    with pytest.raises(ValueError, match="singular"):
        mon.hotelling_t2(df)


def test_shewhart_individuals_in_control_arl_is_about_370():
    det = chart_detector(imr, mu=0.0, sigma=1.0, rules="limits", panels=["i"])
    phase1 = np.zeros(5)
    est = estimate_arl(det, phase1, lambda rng: rng.standard_normal(4000), n_runs=400, seed=1)
    assert est["censored"] == 0
    assert est["arl"] == pytest.approx(1 / 0.0027, rel=0.2)
