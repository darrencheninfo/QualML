"""Result object: tidy outputs, summary text and optional plotting."""

import numpy as np
import pytest

from cqe_ml import spc

DATA = np.array([[10, 11, 12], [11, 11, 14], [9, 10, 11], [12, 13, 11], [20, 21, 22]], float)


def test_points_schema_and_violations():
    res = spc.xbar_r(DATA)
    assert list(res.points.columns) == [
        "chart",
        "subgroup",
        "n",
        "value",
        "cl",
        "lcl",
        "ucl",
        "phase",
        "beyond_limits",
        "violations",
    ]
    assert res.charts == ["xbar", "r"]
    v = res.violations
    assert list(v.columns) == ["chart", "subgroup", "value", "rule", "description"]
    assert not res.in_control or v.empty


def test_in_control_false_when_shifted():
    res = spc.xbar_r(DATA, baseline=4)
    assert not res.in_control
    assert (res.violations["subgroup"] == 5).any()
    text = res.summary()
    assert "xbar" in text and "N1" in text


def test_unknown_panel():
    with pytest.raises(KeyError):
        spc.xbar_r(DATA).chart("s")


def test_plot_smoke():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    fig = spc.xbar_r(DATA, baseline=4).plot()
    assert len(fig.axes) == 2
