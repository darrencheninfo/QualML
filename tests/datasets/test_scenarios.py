"""Hydraulic scenario split and the case study runner (on the synthetic stand-in)."""

import numpy as np
import pandas as pd
import pytest

from qualml.datasets import hydraulic_scenarios, make_hydraulic_standin
from qualml.evaluation import detection_table
from qualml.evaluation.adapters import per_variable_shewhart


def _toy():
    cond = pd.DataFrame(
        {
            "cooler": [100] * 6 + [20, 20, 100, 3],
            "valve": [100] * 6 + [100, 100, 90, 90],
            "pump_leakage": [0] * 10,
            "accumulator": [130] * 10,
            "stable": [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        },
        index=pd.RangeIndex(1, 11, name="cycle"),
    )
    feats = pd.DataFrame(
        {"PS1_mean": np.arange(10.0), "CE_mean": np.ones(10), "TS1_std": np.arange(10.0) ** 2},
        index=cond.index,
    )
    return feats, cond


def test_split_rules():
    f, c = _toy()
    s = hydraulic_scenarios(f, c, phase1_fraction=0.6, min_cycles=1)
    # healthy & stable: cycles 1,2,3,4,6 -> phase1 first 3, holdout 2
    assert list(s.phase1.index) == [1, 2, 3]
    assert list(s.healthy_holdout.index) == [4, 6]
    assert set(s.faults) == {("cooler", 20), ("valve", 90)}  # cycle 10 has two faults
    assert list(s.faults[("cooler", 20)].index) == [7, 8]
    assert "CE_mean" not in s.phase1.columns  # virtual sensor dropped
    assert s.dropped == {"unstable": 1, "multi_fault": 1}


def test_min_cycles_and_index_check():
    f, c = _toy()
    s = hydraulic_scenarios(f, c, min_cycles=2)
    assert set(s.faults) == {("cooler", 20)}
    assert len(s.counts) == 4
    with pytest.raises(ValueError, match="index"):
        hydraulic_scenarios(f.iloc[:-1], c)


def test_per_variable_shewhart_bonferroni():
    rng = np.random.default_rng(0)
    p1 = pd.DataFrame(rng.standard_normal((5000, 4)), columns=list("abcd"))
    ic = pd.DataFrame(rng.standard_normal((20000, 4)), columns=list("abcd"))
    det = per_variable_shewhart(alpha=0.01)
    assert det(p1, ic).mean() == pytest.approx(0.01, abs=0.003)
    shifted = ic.copy()
    shifted["c"] += 6
    assert det(p1, shifted).mean() > 0.99


def test_detection_table_shape():
    rng = np.random.default_rng(1)
    p1 = pd.DataFrame(rng.standard_normal((500, 2)), columns=["a", "b"])
    sets = {"ok": p1.iloc[:100], "bad": p1.iloc[:100] + 10}
    t = detection_table({"shewhart": per_variable_shewhart(0.01)}, p1, sets)
    assert t.loc["bad", "shewhart"] == 1.0
    assert t.loc["ok", "shewhart"] < 0.05


def test_case_study_runs_on_the_standin_and_finds_planted_effects():
    pytest.importorskip("sklearn")
    from qualml.casestudies import run_hydraulic_case_study

    f, c = make_hydraulic_standin(n_cycles=2205, seed=0)
    res = run_hydraulic_case_study(f, c)
    r = res.rates
    assert r.loc["healthy_holdout", "Hotelling T2"] < 0.1
    # the stand-in plants a strong accumulator effect on PS1/PS4 spread
    assert r.loc["accumulator = 90", "Hotelling T2"] > 0.9
    ex = res.explanations.query("detector == 'Hotelling T2' and fault == 'accumulator = 90'")
    assert ex["top_variable"].iloc[0] in {"PS1_std", "PS4_std"}
    md = res.to_markdown()
    assert "Alarm rates" in md and "healthy_holdout" in md
