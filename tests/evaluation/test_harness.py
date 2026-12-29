"""Scoring harness."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from qualml.evaluation import (
    Run,
    calibrate_arl,
    estimate_arl,
    evaluate,
    first_alarm,
    run_length,
    score_run,
    summarize,
)


def test_first_alarm_and_run_length():
    f = [False, False, True, False, True]
    assert first_alarm(f) == 2
    assert first_alarm(f, start=3) == 4
    assert run_length(f) == 3
    assert first_alarm([False, False]) is None
    assert run_length([False]) is None


def test_score_run():
    f = np.zeros(20, bool)
    f[[3, 12, 15]] = True
    s = score_run(f, fault_start=10)
    assert s["false_alarms"] == 1 and s["first_false_alarm"] == 3
    assert s["false_alarm_rate"] == pytest.approx(0.1)
    assert s["detected"] and s["delay"] == 2
    assert s["post_fault_alarm_rate"] == pytest.approx(0.2)
    miss = score_run(np.zeros(20, bool), 10)
    assert not miss["detected"] and math.isnan(miss["delay"])
    ic = score_run(f, None)
    assert ic["false_alarms"] == 3 and not ic["detected"]
    with pytest.raises(ValueError):
        score_run(f, 25)


def _threshold_detector(c):
    def det(phase1, stream):
        return np.abs(np.asarray(stream)) > c

    return det


def test_evaluate_and_summarize():
    runs = [
        Run(None, np.r_[np.zeros(10), np.full(10, 5.0)], 10, "a"),
        Run(None, np.r_[np.zeros(10), np.zeros(10)], 10, "b"),
    ]
    res = evaluate({"c=1": _threshold_detector(1.0)}, runs)
    assert len(res) == 2
    summ = summarize(res).loc["c=1"]
    assert summ["runs"] == 2
    assert summ["detection_rate"] == 0.5
    assert summ["mean_delay"] == 0
    assert summ["false_alarm_rate"] == 0


def test_evaluate_rejects_wrong_length():
    bad = {"bad": lambda p1, s: np.zeros(3, bool)}
    with pytest.raises(ValueError, match="flags"):
        evaluate(bad, [Run(None, np.zeros(10), 5)])


def test_estimate_arl_matches_geometric_mean():
    p = 2 * stats.norm.sf(2.0)  # per-point alarm probability for |z| > 2
    est = estimate_arl(
        _threshold_detector(2.0), None, lambda rng: rng.standard_normal(2000), n_runs=600, seed=3
    )
    assert est["arl"] == pytest.approx(1 / p, rel=0.1)


def test_calibrate_arl_recovers_analytic_threshold():
    target = 100
    out = calibrate_arl(
        _threshold_detector,
        (1.0, 4.0),
        target,
        None,
        lambda rng: rng.standard_normal(3000),
        n_runs=600,
        tol=0.03,
        seed=4,
    )
    exact = stats.norm.isf(1 / (2 * target))  # 2.576
    assert out["param"] == pytest.approx(exact, abs=0.12)
    assert isinstance(out["history"], pd.DataFrame) and len(out["history"]) >= 1
