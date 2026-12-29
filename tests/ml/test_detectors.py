"""ML detectors."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from qualml.datasets import make_shift_stream  # noqa: E402
from qualml.evaluation import evaluate, summarize  # noqa: E402
from qualml.evaluation.adapters import model_detector  # noqa: E402
from qualml.ml import AutoencoderDetector, IsolationForestDetector, PCADetector  # noqa: E402

ALL = [
    lambda **k: PCADetector(**k),
    lambda **k: PCADetector(statistic="t2", **k),
    lambda **k: IsolationForestDetector(n_estimators=100, **k),
    lambda **k: AutoencoderDetector(max_iter=300, **k),
]


@pytest.mark.parametrize("make", ALL)
def test_in_control_false_alarm_rate_near_budget(make):
    run = make_shift_stream(n_phase1=3000, n_stream=3000, fault_start=None, seed=1)
    det = make(false_alarm_rate=0.01).fit(run.phase1)
    rate = det.flags(run.stream).mean()
    assert 0.002 < rate < 0.035


@pytest.mark.parametrize("make", ALL)
def test_detect_output_schema_and_contributions(make):
    run = make_shift_stream(n_phase1=600, n_stream=50, fault_start=10, shift=4.0, seed=2)
    det = make(false_alarm_rate=0.01).fit(run.phase1)
    out = det.detect(run.stream)
    assert list(out.points.columns) == [
        "detector",
        "subgroup",
        "value",
        "ucl",
        "flagged",
        "top_variable",
    ]
    assert out.contributions.shape == (50, 5)
    assert out.contributions.sum(axis=1).to_numpy() == pytest.approx(out.points["value"].to_numpy())
    assert out.flags.dtype == bool
    assert det.score(run.stream) == pytest.approx(out.points["value"].to_numpy())


def test_pca_spe_finds_a_correlation_break_and_names_the_variable():
    run = make_shift_stream(
        n_phase1=2000,
        n_stream=200,
        fault_start=50,
        shift=2.5,
        corr=0.8,
        break_correlation=True,
        seed=3,
    )
    det = PCADetector(n_components=1, false_alarm_rate=0.005).fit(run.phase1)
    out = det.detect(run.stream)
    post = out.points.iloc[50:]
    assert post["flagged"].mean() > 0.8
    assert (post.loc[post["flagged"], "top_variable"] == "x1").mean() > 0.8
    assert out.points.iloc[:50]["flagged"].mean() < 0.06


def test_columns_are_matched_by_name_and_unfitted_raises():
    run = make_shift_stream(n_phase1=400, n_stream=20, fault_start=None, seed=4)
    det = PCADetector(false_alarm_rate=0.01).fit(run.phase1)
    shuffled = run.stream[list(reversed(run.stream.columns))]
    assert det.score(shuffled) == pytest.approx(det.score(run.stream))
    with pytest.raises(RuntimeError):
        PCADetector().score(run.stream)
    with pytest.raises(ValueError):
        PCADetector().fit(run.phase1.iloc[:15])


def test_small_calibration_set_warns():
    run = make_shift_stream(n_phase1=200, n_stream=5, fault_start=None, seed=5)
    with pytest.warns(UserWarning, match="cannot resolve"):
        PCADetector(false_alarm_rate=0.001).fit(run.phase1)


def test_model_detector_runs_in_the_harness():
    runs = [
        make_shift_stream(n_phase1=800, n_stream=100, fault_start=40, shift=5.0, seed=s)
        for s in range(3)
    ]
    res = evaluate(
        {"pca": model_detector(lambda: PCADetector(statistic="t2", false_alarm_rate=0.005))}, runs
    )
    s = summarize(res).loc["pca"]
    assert s["detection_rate"] == 1.0 and s["mean_delay"] < 3


def test_frames_and_arrays_both_work():
    X = np.random.default_rng(0).standard_normal((300, 3))
    a = PCADetector(false_alarm_rate=0.02).fit(X).score(X[:5])
    b = (
        PCADetector(false_alarm_rate=0.02)
        .fit(pd.DataFrame(X, columns=["x1", "x2", "x3"]))
        .score(X[:5])
    )
    assert a == pytest.approx(b)
