"""p, np, c and u charts."""

import numpy as np
import pandas as pd
import pytest

from cqe_ml import spc

# NIST/SEMATECH e-Handbook sec. 6.3.3.2: 30 wafers, 50 chips each, fraction defective.
# The same data is Montgomery's Example 7.1 (orange juice cans), which prints
# pbar = 0.2313, UCL = 0.4102, LCL = 0.0524 and samples 15 and 23 out of control.
NIST_P = [
    0.24,
    0.30,
    0.16,
    0.20,
    0.08,
    0.14,
    0.32,
    0.18,
    0.28,
    0.20,
    0.10,
    0.12,
    0.34,
    0.24,
    0.44,
    0.16,
    0.20,
    0.10,
    0.26,
    0.22,
    0.40,
    0.36,
    0.48,
    0.30,
    0.18,
    0.24,
    0.14,
    0.26,
    0.18,
    0.12,
]
DEFECTIVES = [round(p * 50) for p in NIST_P]

# NIST/SEMATECH e-Handbook sec. 6.3.3.1: defects on 25 wafers.
# Printed: cbar = 400/25 = 16, UCL = 28, LCL = 4.
NIST_C = [
    16,
    14,
    28,
    16,
    12,
    20,
    10,
    12,
    10,
    17,
    19,
    17,
    14,
    16,
    15,
    13,
    14,
    16,
    11,
    20,
    11,
    19,
    16,
    31,
    13,
]


def test_p_chart_textbook():
    assert sum(DEFECTIVES) == 347
    res = spc.p_chart(DEFECTIVES, 50)
    lim = res.limits.loc["p"]
    assert lim["cl"] == pytest.approx(0.2313, abs=5e-5)
    assert lim["ucl"] == pytest.approx(0.4102, abs=5e-5)
    assert lim["lcl"] == pytest.approx(0.0524, abs=5e-5)
    assert not lim["limits_vary"]
    beyond = res.chart("p").query("beyond_limits")["subgroup"].tolist()
    assert beyond == [15, 23]


def test_np_chart_consistent_with_p_chart():
    p = spc.p_chart(DEFECTIVES, 50, rules=None).limits.loc["p"]
    npc = spc.np_chart(DEFECTIVES, 50, rules=None).limits.loc["np"]
    for col in ("cl", "ucl", "lcl"):
        assert npc[col] == pytest.approx(50 * p[col])
    beyond = spc.np_chart(DEFECTIVES, 50).chart("np").query("beyond_limits")["subgroup"]
    assert beyond.tolist() == [15, 23]


def test_c_chart_textbook():
    res = spc.c_chart(NIST_C)
    lim = res.limits.loc["c"]
    assert (lim["cl"], lim["ucl"], lim["lcl"]) == pytest.approx((16, 28, 4))
    pts = res.chart("c")
    # wafer 24 (31 defects) is beyond the UCL; wafer 3 (28) sits exactly on it and
    # is not beyond, since "beyond" means strictly outside the limits.
    assert pts.query("beyond_limits")["subgroup"].tolist() == [24]
    assert not pts.loc[2, "beyond_limits"]


def test_u_chart_montgomery_summary():
    # Montgomery Example 7.4 (personal computers, 20 samples of 5 units):
    # ubar = 1.93, UCL = 3.79, LCL = 0.07.
    lim = spc.u_limits(1.93, 5)
    assert lim.ucl == pytest.approx(3.79, abs=5e-3)
    assert lim.lcl == pytest.approx(0.07, abs=5e-3)


def test_u_chart_with_one_unit_equals_c_chart():
    u = spc.u_chart(NIST_C, 1).limits.loc["u"]
    c = spc.c_chart(NIST_C).limits.loc["c"]
    assert u[["cl", "lcl", "ucl"]].tolist() == pytest.approx(c[["cl", "lcl", "ucl"]].tolist())


def test_variable_sample_sizes_give_per_point_limits():
    d = [5, 8, 3, 10]
    n = [100, 150, 80, 200]
    res = spc.p_chart(d, n, rules=None)
    pbar = sum(d) / sum(n)
    pts = res.chart("p")
    assert res.limits.loc["p", "limits_vary"]
    for i in range(4):
        half = 3 * np.sqrt(pbar * (1 - pbar) / n[i])
        assert pts.loc[i, "ucl"] == pytest.approx(pbar + half)
        assert pts.loc[i, "lcl"] == pytest.approx(max(0.0, pbar - half))
        assert pts.loc[i, "value"] == pytest.approx(d[i] / n[i])

    u = spc.u_chart([4, 9, 2], [2.0, 3.0, 1.5], rules=None).chart("u")
    ubar = 15 / 6.5
    assert u.loc[1, "ucl"] == pytest.approx(ubar + 3 * np.sqrt(ubar / 3.0))


def test_dataframe_columns_and_labels():
    df = pd.DataFrame({"lot": ["L1", "L2", "L3"], "bad": [2, 3, 1], "n": [40, 40, 40]})
    df = df.set_index("lot")
    res = spc.p_chart("bad", "n", data=df)
    assert res.chart("p")["subgroup"].tolist() == ["L1", "L2", "L3"]


def test_standard_given_and_lcl_clipping():
    lim = spc.c_chart([1, 2, 0, 1], c0=2.0).limits.loc["c"]
    assert lim["lcl"] == 0.0 and lim["cl"] == 2.0
    lim = spc.p_limits(0.02, 50)
    assert lim.lcl == 0.0


def test_attribute_input_validation():
    with pytest.raises(ValueError, match="exceed"):
        spc.p_chart([5, 60], 50)
    with pytest.raises(ValueError, match="non-negative"):
        spc.c_chart([1, -1, 2])
    with pytest.raises(ValueError, match="constant"):
        spc.np_chart([1, 2], [50, 60])
