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
    s = hydraulic_scenarios(f, c, phase1_fraction=0.6, min_cycles=1, split="chronological")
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
    assert res.design == "all_optimal"
    r = res.rates.loc["all"]
    assert r.loc["healthy_holdout", "Hotelling T2"] < 0.1
    # the stand-in plants a strong accumulator effect on PS1/PS4 spread
    assert r.loc["accumulator = 90", "Hotelling T2"] > 0.9
    ex = res.explanations.query("detector == 'Hotelling T2' and fault == 'accumulator = 90'")
    assert ex["top_variable"].iloc[0] in {"PS1_std", "PS4_std"}
    md = res.to_markdown()
    assert "Alarm rates" in md and "healthy_holdout" in md


def test_component_scenarios_lets_other_components_vary():
    from qualml.datasets import component_scenarios

    f, c = _toy()
    s = component_scenarios(f, c, "cooler", min_cycles=1)
    # cooler optimal & stable: cycles 1,2,3,4,6,9 (cycle 9 has a valve fault, allowed)
    assert sorted(s.phase1.index.tolist() + s.healthy_holdout.index.tolist()) == [1, 2, 3, 4, 6, 9]
    assert set(s.faults) == {("cooler", 20), ("cooler", 3)}
    with pytest.raises(ValueError):
        component_scenarios(f, c, "gearbox")


def test_auto_design_falls_back_to_per_component_when_few_healthy_cycles():
    pytest.importorskip("sklearn")
    from qualml.casestudies import run_hydraulic_case_study

    f, c = make_hydraulic_standin(n_cycles=1500, seed=1)
    c = c.copy()
    # like the real rig: almost no cycle has every component optimal
    all_ok = (
        (c["cooler"] == 100)
        & (c["valve"] == 100)
        & (c["pump_leakage"] == 0)
        & (c["accumulator"] == 130)
    )
    c.loc[all_ok[all_ok].index[10:], "valve"] = 90
    res = run_hydraulic_case_study(f, c, explain=False)
    assert res.design == "per_component"
    assert set(res.rates.index.get_level_values("scope")) == {
        "cooler",
        "valve",
        "pump_leakage",
        "accumulator",
    }
    assert any("judged on its own" in n for n in res.notes)
    cool = res.rates.loc["cooler"]
    assert cool.loc["healthy_holdout", "Hotelling T2"] < 0.1
    assert cool.loc["cooler = 3", "Hotelling T2"] > cool.loc["healthy_holdout", "Hotelling T2"]
    assert "judged on its own" in res.to_markdown()


def _nested_loop_standin():
    """Stand-in reordered like the real rig: the cooler level changes slowest."""
    f, c = make_hydraulic_standin(n_cycles=2205, seed=3)
    order = c["cooler"].map({100: 0, 20: 1, 3: 2}).sort_values(kind="stable").index
    f, c = f.loc[order], c.loc[order]
    idx = pd.RangeIndex(1, len(c) + 1, name="cycle")
    f.index, c.index = idx, idx
    return f, c


def test_stratified_split_balances_other_components():
    from qualml.datasets import component_scenarios

    f, c = _nested_loop_standin()
    chrono = component_scenarios(f, c, "valve", split="chronological")
    strat = component_scenarios(f, c, "valve")
    assert chrono.imbalance > 0.5  # Phase I is nearly all cooler=100, the holdout is not
    assert strat.imbalance < 0.05
    assert len(strat.phase1) + len(strat.healthy_holdout) == len(chrono.phase1) + len(
        chrono.healthy_holdout
    )
    assert strat.phase1.index.is_monotonic_increasing  # time order kept inside Phase I


def test_chronological_split_reproduces_the_first_real_run_failure():
    pytest.importorskip("sklearn")
    from qualml.casestudies import run_hydraulic_case_study
    from qualml.evaluation.adapters import per_variable_shewhart

    f, c = _nested_loop_standin()
    dets = {"Shewhart per feature": per_variable_shewhart(0.01)}
    bad = run_hydraulic_case_study(f, c, design="per_component", detectors=dets,
                                   explain=False, split="chronological")
    good = run_hydraulic_case_study(f, c, design="per_component", detectors=dets, explain=False)
    far_bad = bad.rates.loc[("valve", "healthy_holdout"), "Shewhart per feature"]
    far_good = good.rates.loc[("valve", "healthy_holdout"), "Shewhart per feature"]
    assert far_bad > 0.3 and far_good < 0.1
    assert any("differ in the other components" in n for n in bad.notes)
