"""Turn the hydraulic rig's condition labels into Phase I and per-fault test sets.

The rig cycles through component conditions on purpose, so the data is a test
sequence, not a production record. The split used here:

* **healthy**: every component at its optimal level and the stable flag at 0.
  A ``phase1_fraction`` share of them is Phase I and the rest is a held-out
  healthy set for the false-alarm rate. The split is random and, in the
  per-component design, stratified on the other components' levels
  (``split="stratified"``, the default). The rig runs its conditions in nested
  loops, so a chronological split (``split="chronological"``) puts different
  operating states in Phase I and the holdout, and every detector then "finds"
  the change of state. That happened on the first real-data run.
* **single-fault sets**: cycles where exactly one component is degraded and the
  others are optimal, one set per (component, level). Cycles with several
  degradations at once are left out, so a detection can be tied to one cause.
* **unstable cycles** (stable flag 1) are dropped everywhere by default.

Virtual sensors CE, CP and SE are derived from other sensors; they are dropped by
default so they do not count as independent evidence.

On the real rig almost no cycles have all four components optimal at once (about
ten), too few for Phase I. :func:`component_scenarios` is the alternative: it
judges one component at a time, with Phase I = cycles where that component is
optimal and the others vary freely. That is harder (the other components' faults
become in-control noise) and closer to monitoring one asset among many.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

__all__ = [
    "HYDRAULIC_OPTIMAL",
    "VIRTUAL_SENSORS",
    "CycleScenarios",
    "component_scenarios",
    "hydraulic_scenarios",
]

HYDRAULIC_OPTIMAL = {"cooler": 100, "valve": 100, "pump_leakage": 0, "accumulator": 130}
VIRTUAL_SENSORS = ("CE", "CP", "SE")


@dataclass(frozen=True)
class CycleScenarios:
    phase1: pd.DataFrame
    healthy_holdout: pd.DataFrame
    faults: dict[tuple[str, float], pd.DataFrame]
    counts: pd.DataFrame
    dropped: dict[str, int] = field(default_factory=dict)
    imbalance: float = 0.0  # largest share gap, Phase I vs holdout, in other components' levels


def hydraulic_scenarios(
    features: pd.DataFrame,
    conditions: pd.DataFrame,
    *,
    phase1_fraction: float = 0.6,
    drop_unstable: bool = True,
    drop_virtual: bool = True,
    min_cycles: int = 10,
    split: str = "stratified",
    seed: int = 0,
) -> CycleScenarios:
    """Split hydraulic cycles into Phase I, held-out healthy and single-fault sets.

    Fault sets with fewer than ``min_cycles`` cycles are left out of ``faults`` but
    still listed in ``counts``.
    """
    if not features.index.equals(conditions.index):
        raise ValueError("features and conditions must share the same cycle index")
    if not 0 < phase1_fraction < 1:
        raise ValueError("phase1_fraction must be in (0, 1)")
    feats = features
    if drop_virtual:
        keep = [c for c in feats.columns if c.split("_")[0] not in VIRTUAL_SENSORS]
        feats = feats[keep]
    cond = conditions
    dropped = {}
    if drop_unstable:
        stable = cond["stable"] == 0
        dropped["unstable"] = int((~stable).sum())
        feats, cond = feats[stable], cond[stable]

    degraded = pd.DataFrame(
        {c: cond[c] != v for c, v in HYDRAULIC_OPTIMAL.items()}, index=cond.index
    )
    n_bad = degraded.sum(axis=1)
    healthy = feats[n_bad == 0]
    dropped["multi_fault"] = int((n_bad > 1).sum())
    if len(healthy) < 4:
        raise ValueError(f"only {len(healthy)} healthy cycles; cannot build Phase I")
    i1, i2 = _split(cond.loc[healthy.index], phase1_fraction, split, seed, ())
    phase1, holdout = healthy.loc[i1], healthy.loc[i2]

    rows = [
        {"set": "phase1", "component": "", "level": None, "cycles": len(phase1)},
        {"set": "healthy_holdout", "component": "", "level": None, "cycles": len(holdout)},
    ]
    faults = {}
    single = n_bad == 1
    for comp in HYDRAULIC_OPTIMAL:
        mask = single & degraded[comp]
        for level, idx in cond[mask].groupby(comp).groups.items():
            subset = feats.loc[idx]
            rows.append({"set": "fault", "component": comp, "level": level, "cycles": len(subset)})
            if len(subset) >= min_cycles:
                faults[(comp, level)] = subset
    counts = pd.DataFrame(rows)
    return CycleScenarios(phase1, holdout, faults, counts, dropped)


def _split(healthy_cond, fraction, split, seed, strata):
    """Return (phase1 index, holdout index) for the healthy cycles."""
    import numpy as np

    if split == "chronological":
        k = int(round(len(healthy_cond) * fraction))
        return healthy_cond.index[:k], healthy_cond.index[k:]
    if split not in ("stratified", "random"):
        raise ValueError("split must be 'stratified', 'random' or 'chronological'")
    rng = np.random.default_rng(seed)
    groups = (
        healthy_cond.groupby(list(strata)).groups.values()
        if split == "stratified" and strata
        else [healthy_cond.index]
    )
    p1 = []
    for idx in groups:
        idx = np.asarray(idx)
        k = int(round(len(idx) * fraction))
        p1.extend(rng.permutation(idx)[:k].tolist())
    p1 = healthy_cond.index[healthy_cond.index.isin(p1)]
    return p1, healthy_cond.index.difference(p1)


def _imbalance(cond, p1, ho, cols):
    gaps = [0.0]
    for c in cols:
        a = cond.loc[p1, c].value_counts(normalize=True)
        b = cond.loc[ho, c].value_counts(normalize=True)
        gaps.append(float(a.sub(b, fill_value=0).abs().max()))
    return max(gaps)


def _prep(features, conditions, drop_unstable, drop_virtual):
    if not features.index.equals(conditions.index):
        raise ValueError("features and conditions must share the same cycle index")
    feats, cond, dropped = features, conditions, {}
    if drop_virtual:
        keep = [c for c in feats.columns if c.split("_")[0] not in VIRTUAL_SENSORS]
        feats = feats[keep]
    if drop_unstable:
        stable = cond["stable"] == 0
        dropped["unstable"] = int((~stable).sum())
        feats, cond = feats[stable], cond[stable]
    return feats, cond, dropped


def component_scenarios(
    features: pd.DataFrame,
    conditions: pd.DataFrame,
    component: str,
    *,
    phase1_fraction: float = 0.6,
    drop_unstable: bool = True,
    drop_virtual: bool = True,
    min_cycles: int = 10,
    split: str = "stratified",
    seed: int = 0,
) -> CycleScenarios:
    """Phase I / held-out healthy / fault sets for one component, others unrestricted."""
    if component not in HYDRAULIC_OPTIMAL:
        raise ValueError(f"component must be one of {list(HYDRAULIC_OPTIMAL)}")
    if not 0 < phase1_fraction < 1:
        raise ValueError("phase1_fraction must be in (0, 1)")
    feats, cond, dropped = _prep(features, conditions, drop_unstable, drop_virtual)
    ok = cond[component] == HYDRAULIC_OPTIMAL[component]
    healthy = feats[ok]
    if len(healthy) < 4:
        raise ValueError(f"only {len(healthy)} cycles with {component} optimal")
    others = [c for c in HYDRAULIC_OPTIMAL if c != component]
    hc = cond.loc[healthy.index]
    i1, i2 = _split(hc, phase1_fraction, split, seed, others)
    phase1, holdout = healthy.loc[i1], healthy.loc[i2]
    imbalance = _imbalance(hc, i1, i2, others)
    rows = [
        {"set": "phase1", "component": component, "level": None, "cycles": len(phase1)},
        {"set": "healthy_holdout", "component": component, "level": None, "cycles": len(holdout)},
    ]
    faults = {}
    for level, idx in cond[~ok].groupby(component).groups.items():
        subset = feats.loc[idx]
        rows.append({"set": "fault", "component": component, "level": level, "cycles": len(subset)})
        if len(subset) >= min_cycles:
            faults[(component, level)] = subset
    return CycleScenarios(phase1, holdout, faults, pd.DataFrame(rows), dropped, imbalance)
