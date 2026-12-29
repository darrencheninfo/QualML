"""X-bar/R, X-bar/S and I-MR charts."""

import numpy as np
import pandas as pd
import pytest

from qualml import spc

# ---------------------------------------------------------------------------
# Textbook summary-statistic examples
# ---------------------------------------------------------------------------


def test_montgomery_piston_ring_xbar_r():
    # Montgomery, Introduction to SQC, Example 6.1 (piston ring inside diameter):
    # 25 samples of n=5, xbarbar = 74.001, Rbar = 0.023.
    # Printed: UCL = 74.014, LCL = 73.988; R chart UCL = 0.049, LCL = 0.
    lim = spc.xbar_r_limits(74.001, 0.023, 5)
    assert lim["xbar"].ucl == pytest.approx(74.014, abs=5e-4)
    assert lim["xbar"].lcl == pytest.approx(73.988, abs=5e-4)
    assert lim["r"].ucl == pytest.approx(0.049, abs=5e-4)
    assert lim["r"].lcl == 0.0
    assert lim["r"].cl == pytest.approx(0.023)


def test_montgomery_piston_ring_xbar_s():
    # Same data on an X-bar/S chart: sbar = 0.0094.
    # Printed: UCL = 74.014, LCL = 73.988; S chart UCL = 0.0196, LCL = 0.
    lim = spc.xbar_s_limits(74.001, 0.0094, 5)
    assert lim["xbar"].ucl == pytest.approx(74.014, abs=5e-4)
    assert lim["xbar"].lcl == pytest.approx(73.988, abs=5e-4)
    assert lim["s"].ucl == pytest.approx(0.0196, abs=5e-5)
    assert lim["s"].lcl == 0.0


# NIST/SEMATECH e-Handbook of Statistical Methods, sec. 6.3.2.2, flow rate example.
NIST_FLOW = [49.6, 47.6, 49.9, 51.3, 47.8, 51.2, 52.6, 52.4, 53.6, 52.1]


def test_nist_individuals_chart():
    res = spc.imr(NIST_FLOW)
    i = res.limits.loc["i"]
    mr = res.limits.loc["mr"]
    # Printed: xbar = 50.81, MRbar = 1.8778, UCL = 55.8041, LCL = 45.8159 (with d2 = 1.128).
    assert i["cl"] == pytest.approx(50.81, abs=1e-9)
    assert mr["cl"] == pytest.approx(1.8778, abs=5e-5)
    # This library uses unrounded d2 = 1.128379, so limits differ from the printed
    # ones by about 0.0017. Within 0.002 of NIST:
    assert i["ucl"] == pytest.approx(55.8041, abs=2e-3)
    assert i["lcl"] == pytest.approx(45.8159, abs=2e-3)
    # ...and exactly what the formula gives with unrounded d2:
    assert i["ucl"] == pytest.approx(50.81 + 3 * (16.9 / 9) / (2 / np.sqrt(np.pi)), abs=1e-4)
    # MR chart: UCL = D4(2) * MRbar = 3.267 * 1.8778
    assert mr["ucl"] == pytest.approx(3.267 * 1.8778, abs=2e-3)
    assert mr["lcl"] == 0.0
    # NIST: in control
    assert res.in_control
    assert np.isnan(res.chart("mr")["value"].iloc[0])


# ---------------------------------------------------------------------------
# Raw-data paths, checked against hand arithmetic
# ---------------------------------------------------------------------------

WIDE = np.array(
    [
        [10.0, 11.0, 12.0],
        [11.0, 11.0, 14.0],
        [9.0, 10.0, 11.0],
        [12.0, 13.0, 11.0],
    ]
)


def test_xbar_r_by_hand():
    res = spc.xbar_r(WIDE, rules=None)
    # subgroup means 11, 12, 10, 12 -> xbarbar 11.25; ranges 2, 3, 2, 2 -> Rbar 2.25
    a2, d3_, d4 = 1.023, 0.0, 2.574  # published, n = 3
    x = res.limits.loc["xbar"]
    assert x["cl"] == pytest.approx(11.25)
    assert x["ucl"] == pytest.approx(11.25 + a2 * 2.25, abs=2e-3)
    assert x["lcl"] == pytest.approx(11.25 - a2 * 2.25, abs=2e-3)
    r = res.limits.loc["r"]
    assert r["cl"] == pytest.approx(2.25)
    assert r["ucl"] == pytest.approx(d4 * 2.25, abs=2e-3)
    assert r["lcl"] == d3_
    assert res.sigma_hat == pytest.approx(2.25 / 1.693, abs=1e-3)
    assert list(res.chart("xbar")["value"]) == [11, 12, 10, 12]


def test_long_and_wide_inputs_agree():
    long = pd.DataFrame(
        {
            "sample": np.repeat(["a", "b", "c", "d"], 3),
            "x": WIDE.ravel(),
        }
    )
    a = spc.xbar_r(WIDE)
    b = spc.xbar_r(long, value="x", subgroup="sample")
    pd.testing.assert_frame_equal(a.limits, b.limits)
    assert list(b.chart("xbar")["subgroup"]) == ["a", "b", "c", "d"]


def test_xbar_s_equal_n_by_hand():
    res = spc.xbar_s(WIDE, rules=None)
    s = WIDE.std(axis=1, ddof=1)
    sbar = s.mean()
    a3, b4 = 1.954, 2.568  # published, n = 3
    assert res.limits.loc["s", "cl"] == pytest.approx(sbar)
    assert res.limits.loc["xbar", "ucl"] == pytest.approx(11.25 + a3 * sbar, abs=2e-3)
    assert res.limits.loc["s", "ucl"] == pytest.approx(b4 * sbar, abs=2e-3)
    assert res.limits.loc["s", "lcl"] == 0.0


def test_xbar_s_unequal_n_uses_pooled_s_and_per_point_limits():
    groups = [[10, 11, 12, 13], [11, 11, 14], [9, 10, 11, 10, 12], [12, 13]]
    res = spc.xbar_s(groups, rules=None)
    n = np.array([len(g) for g in groups])
    s = np.array([np.std(g, ddof=1) for g in groups])
    xbar = np.array([np.mean(g) for g in groups])
    sbar = np.sqrt(((n - 1) * s**2).sum() / (n - 1).sum())
    xbb = (n * xbar).sum() / n.sum()
    pts = res.chart("xbar")
    assert res.limits.loc["xbar", "limits_vary"]
    for i, ni in enumerate(n):
        a3 = spc.chart_constants(int(ni))["A3"]
        assert pts.loc[i, "ucl"] == pytest.approx(xbb + a3 * sbar)
    assert res.limits.loc["s", "method"] == "pooled s"


def test_xbar_r_rejects_unequal_n():
    with pytest.raises(ValueError, match="equal subgroup sizes"):
        spc.xbar_r([[1, 2, 3], [1, 2]])


def test_xbar_s_rejects_singletons():
    with pytest.raises(ValueError, match="at least 2"):
        spc.xbar_s([[1.0], [1.0, 2.0]])


def test_standard_values_given():
    res = spc.xbar_r(WIDE, mu=11.0, sigma=1.0, rules=None)
    k = spc.chart_constants(3)
    assert res.limits.loc["xbar", "cl"] == 11.0
    assert res.limits.loc["xbar", "ucl"] == pytest.approx(11.0 + 3 / np.sqrt(3))
    assert res.limits.loc["r", "cl"] == pytest.approx(k["d2"])
    assert res.limits.loc["r", "ucl"] == pytest.approx(k["D2"])
    assert res.limits.loc["xbar", "method"] == "standard given"
    assert res.sigma_hat == 1.0


def test_baseline_phase_one_limits_applied_to_phase_two():
    rng = np.random.default_rng(3)
    data = rng.normal(100, 2, size=(30, 5))
    data[25:] += 6  # a shift after the baseline
    res = spc.xbar_r(data, baseline=20)
    base = spc.xbar_r(data[:20])
    pd.testing.assert_series_equal(
        res.limits.loc["xbar", ["cl", "lcl", "ucl"]], base.limits.loc["xbar", ["cl", "lcl", "ucl"]]
    )
    phases = res.chart("xbar")["phase"]
    assert (phases[:20] == "I").all() and (phases[20:] == "II").all()
    # the shifted Phase II subgroups are caught
    flagged = res.chart("xbar").query("beyond_limits")["subgroup"].tolist()
    assert flagged and all(f > 25 for f in flagged)


def test_baseline_by_labels_and_mask():
    a = spc.xbar_r(WIDE, baseline=[1, 2, 3])
    b = spc.xbar_r(WIDE, baseline=np.array([True, True, True, False]))
    c = spc.xbar_r(WIDE, baseline=slice(0, 3))
    pd.testing.assert_frame_equal(a.limits, b.limits)
    pd.testing.assert_frame_equal(a.limits, c.limits)
    with pytest.raises(ValueError):
        spc.xbar_r(WIDE, baseline=1)


def test_imr_baseline_uses_only_within_baseline_moving_ranges():
    x = [1.0, 2.0, 1.0, 2.0, 50.0, 1.0]
    res = spc.imr(x, baseline=4)
    assert res.limits.loc["mr", "cl"] == pytest.approx(1.0)  # MRs 1,1,1 only
    assert res.limits.loc["i", "cl"] == pytest.approx(1.5)
    assert res.chart("i").loc[4, "beyond_limits"]


def test_dispersion_panels_get_rule_one_only_by_default():
    res = spc.xbar_r(WIDE)
    assert res.rules["xbar"][0] == "N1" and len(res.rules["xbar"]) == 8
    assert res.rules["r"] == ("N1",)
    res2 = spc.xbar_r(WIDE, rules="western_electric", rules_on_dispersion=True)
    assert res2.rules["r"] == ("WE1", "WE2", "WE3", "WE4")
