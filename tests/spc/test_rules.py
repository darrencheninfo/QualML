"""Western Electric and Nelson run rules on constructed sequences (CL 0, sigma 1)."""

import numpy as np
import pytest

from cqe_ml.spc import check_rules
from cqe_ml.spc.rules import resolve_rules


def flags(values, rule):
    return check_rules(np.asarray(values, float), 0.0, 3.0, -3.0, rules=[rule])[rule].to_numpy()


def where(values, rule):
    return np.flatnonzero(flags(values, rule)).tolist()


def test_rule1_beyond_limits_is_strict():
    assert where([0, 3.0, -3.0, 3.01, -3.5], "N1") == [3, 4]


def test_rule2_nine_same_side():
    assert where([0.5] * 9, "N2") == [8]
    assert where([0.5] * 8, "N2") == []
    assert where([0.5] * 4 + [0.0] + [0.5] * 5, "N2") == []  # a point on the CL breaks the run
    assert where([0.5] * 10, "N2") == [8, 9]  # each later point while the run continues


def test_we4_eight_same_side():
    assert where([-0.5] * 8, "WE4") == [7]


def test_rule3_six_trending():
    assert where([0, 0.1, 0.2, 0.3, 0.4, 0.5], "N3") == [5]
    assert where([0.5, 0.4, 0.3, 0.2, 0.1, 0.0], "N3") == [5]
    assert where([0, 0.1, 0.2, 0.3, 0.4], "N3") == []
    assert where([0, 0.1, 0.2, 0.2, 0.3, 0.4], "N3") == []  # a tie breaks the trend


def test_rule4_fourteen_alternating():
    alt = [0.5 if i % 2 else -0.5 for i in range(14)]
    assert where(alt, "N4") == [13]
    assert where(alt[:13], "N4") == []


def test_rule5_two_of_three_beyond_two_sigma():
    assert where([0, 2.5, 0, 2.5], "N5") == [3]
    assert where([2.5, 2.5], "N5") == [1]
    assert where([2.5, -2.5, 0], "N5") == []  # opposite sides
    assert where([2.5, 0, 0, 2.5], "N5") == []  # 2 of 4, not 2 of 3


def test_rule6_four_of_five_beyond_one_sigma():
    assert where([1.5, 1.5, 0, 1.5, 1.5], "N6") == [4]
    assert where([1.5, 1.5, 0, 0, 1.5, 1.5], "N6") == []


def test_rule7_fifteen_hugging_center():
    hug = ([0.2, 0.3, -0.2, -0.3] * 4)[:15]
    assert where(hug, "N7") == [14]
    assert where(hug[:14], "N7") == []


def test_rule8_eight_avoiding_center():
    mix = [1.5, -1.5, 1.6, -1.6, 1.5, -1.5, 1.7, -1.7]
    assert where(mix, "N8") == [7]
    assert where(mix[:7] + [0.5], "N8") == []


def test_missing_value_breaks_runs():
    assert where([0.5] * 5 + [np.nan] + [0.5] * 5, "N2") == []
    assert not flags([np.nan, 4.0], "N1")[0]


def test_per_point_limits_set_the_zones():
    # same z-pattern expressed with different sigma at each point
    ucl = np.array([3.0, 6.0, 1.5])
    vals = np.array([2.5, 5.0, 1.25])  # z = 2.5 at every point
    out = check_rules(vals, 0.0, ucl, -ucl, rules=["N5"])["N5"].tolist()
    assert out == [False, True, True]
    # with one fixed sigma of 1 the middle point would instead be beyond the limits
    fixed = check_rules(vals, 0.0, 3.0, -3.0, rules=["N1"])["N1"].tolist()
    assert fixed == [False, True, False]


def test_rulesets_and_validation():
    assert resolve_rules("nelson") == ("N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8")
    assert resolve_rules("Western Electric") == ("WE1", "WE2", "WE3", "WE4")
    assert resolve_rules(None) == ()
    assert resolve_rules(["n1", "N2", "N1"]) == ("N1", "N2")
    with pytest.raises(ValueError):
        resolve_rules(["N9"])


def test_in_control_noise_rarely_flags_rule1():
    rng = np.random.default_rng(11)
    x = rng.standard_normal(20_000)
    rate = flags(x, "N1").mean()
    assert rate == pytest.approx(0.0027, abs=0.0012)
