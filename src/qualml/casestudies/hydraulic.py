"""SPC versus ML on the UCI hydraulic test rig.

Question: on per-cycle sensor features, which detectors flag each degraded
component (cooler, valve, pump leakage, accumulator), at what false-alarm cost,
and do their explanations point at a sensor an engineer would check?

Design (see ``qualml.datasets.scenarios`` and the project's data card). The
healthy cycles are split at random, stratified on the other components' levels,
because the rig's recording order follows its nested test loops:

* Phase I = first part of the healthy, stable cycles; every detector learns
  only from it.
* False-alarm rate = alarm rate on the held-out healthy cycles.
* Detection rate = alarm rate on each single-fault set (one component degraded,
  the rest optimal).
* Every detector gets the same nominal per-cycle false-alarm budget ``alpha``.
  With a small Phase I the realized rates differ from it; they are reported, not
  assumed.

Cycles are scored as independent observations. The rig's recording order is a
designed test sequence, not process time, so run lengths and detection delays
are not reported here.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..datasets.scenarios import CycleScenarios, hydraulic_scenarios
from ..evaluation.adapters import chart_detector, model_detector, per_variable_shewhart
from ..evaluation.harness import detection_table

__all__ = ["CaseStudyResult", "default_detectors", "run_hydraulic_case_study"]


@dataclass(frozen=True)
class CaseStudyResult:
    design: str  # "all_optimal" or "per_component"
    counts: pd.DataFrame  # cycles per set
    rates: pd.DataFrame  # rows: (scope, set); cols: cycles + detectors
    explanations: pd.DataFrame  # top variable per (detector, fault set)
    notes: list[str]
    dropped: dict

    def to_markdown(self) -> str:
        design = {
            "all_optimal": "Phase I = cycles with all four components optimal.",
            "per_component": (
                "Each component is judged on its own: Phase I = cycles where that "
                "component is optimal, the other components varying freely."
            ),
        }[self.design]
        lines = ["# Hydraulic rig: SPC versus ML", "", design, ""]
        lines += ["## Data used", "", _md(self.counts, index=False), ""]
        lines += [
            f"Dropped: {self.dropped.get('unstable', 0)} unstable cycles"
            + (
                f", {self.dropped['multi_fault']} cycles with more than one degraded component."
                if "multi_fault" in self.dropped
                else "."
            ),
            "",
            "## Alarm rates",
            "",
            "Rows `healthy_holdout` are false-alarm rates; every other row is a detection rate.",
            "",
            _md(self.rates.round(3)),
            "",
            "## What each detector points at",
            "",
            "Most common top-contributing variable among flagged cycles, and its share.",
            "",
            _md(self.explanations, index=False) if len(self.explanations) else "(none)",
            "",
        ]
        if self.notes:
            lines += ["## Notes", ""] + [f"- {n}" for n in self.notes] + [""]
        return "\n".join(lines)


def _md(df: pd.DataFrame, index: bool = True) -> str:
    """Markdown table without the optional ``tabulate`` dependency."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]

    def fmt(v):
        if isinstance(v, float):
            return "" if np.isnan(v) else f"{v:g}"
        return str(v)

    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def _label(key) -> str:
    comp, level = key
    return f"{comp} = {level:g}"


def default_detectors(alpha: float) -> dict[str, Any]:
    from ..ml import AutoencoderDetector, IsolationForestDetector, PCADetector
    from ..monitoring import hotelling_t2

    return {
        "Shewhart per feature": per_variable_shewhart(alpha),
        "Hotelling T2": chart_detector(hotelling_t2, alpha=alpha),
        "PCA SPE": model_detector(lambda: PCADetector(n_components=0.9, false_alarm_rate=alpha)),
        "PCA T2": model_detector(
            lambda: PCADetector(n_components=0.9, statistic="t2", false_alarm_rate=alpha)
        ),
        "Isolation Forest": model_detector(lambda: IsolationForestDetector(false_alarm_rate=alpha)),
        "Autoencoder": model_detector(
            lambda: AutoencoderDetector(max_iter=800, false_alarm_rate=alpha)
        ),
    }


def _explain(scen: CycleScenarios, alpha: float, notes: list[str]) -> pd.DataFrame:
    from ..ml import IsolationForestDetector, PCADetector
    from ..monitoring import hotelling_t2

    rows = []
    fitted = {}
    for name, m in {
        "PCA SPE": PCADetector(n_components=0.9, false_alarm_rate=alpha),
        "Isolation Forest": IsolationForestDetector(false_alarm_rate=alpha),
    }.items():
        try:
            fitted[name] = m.fit(scen.phase1)
        except ValueError as exc:
            notes.append(f"{name} explanations skipped: {exc}")
    for key, data in scen.faults.items():
        for name, m in fitted.items():
            out = m.detect(data)
            hit = out.points[out.points["flagged"]]
            if len(hit):
                top = hit["top_variable"].value_counts()
                rows.append(
                    {
                        "fault": _label(key),
                        "detector": name,
                        "top_variable": top.index[0],
                        "share": round(top.iloc[0] / len(hit), 2),
                        "flagged": len(hit),
                    }
                )
        both = pd.concat([scen.phase1, data], ignore_index=True)
        try:
            res = hotelling_t2(both, baseline=len(scen.phase1), alpha=alpha)
        except ValueError:
            continue
        pts = res.chart("t2")
        contrib = res.extras["contributions"].reset_index(drop=True)
        mask = (pts["phase"] == "II") & pts["beyond_limits"]
        if mask.any():
            top = contrib[mask.to_numpy()].idxmax(axis=1).value_counts()
            rows.append(
                {
                    "fault": _label(key),
                    "detector": "Hotelling T2",
                    "top_variable": top.index[0],
                    "share": round(top.iloc[0] / int(mask.sum()), 2),
                    "flagged": int(mask.sum()),
                }
            )
    return pd.DataFrame(rows, columns=["fault", "detector", "top_variable", "share", "flagged"])


def _score(scen: CycleScenarios, dets: Mapping[str, Any], scope: str, notes: list[str]):
    m, p = scen.phase1.shape
    tag = f"{scope}: " if scope else ""
    if scen.imbalance > 0.15:
        notes.append(
            f"{tag}Phase I and the healthy holdout differ in the other components' levels "
            f"(largest share gap {scen.imbalance:.2f}), so the false-alarm rate partly "
            "measures that difference. Use split='stratified'."
        )
    if m < 10 * p:
        notes.append(
            f"{tag}Phase I has {m} cycles for {p} features (under 10 per feature), so "
            "covariance-based limits (T2, PCA) are noisy."
        )
    sets = {"healthy_holdout": scen.healthy_holdout}
    sets.update({_label(k): v for k, v in scen.faults.items()})
    usable = {}
    for name, det in dets.items():
        try:
            det(scen.phase1, scen.healthy_holdout.iloc[:2])
            usable[name] = det
        except ValueError as exc:
            notes.append(f"{tag}{name} skipped: {exc}")
    rates = detection_table(usable, scen.phase1, sets)
    rates.insert(0, "cycles", pd.Series({k: len(v) for k, v in sets.items()}))
    rates.index = pd.MultiIndex.from_product(
        [[scope or "all"], rates.index], names=["scope", "set"]
    )
    return rates


def run_hydraulic_case_study(
    features: pd.DataFrame,
    conditions: pd.DataFrame,
    *,
    alpha: float = 0.01,
    design: str = "auto",
    detectors: Mapping[str, Any] | None = None,
    phase1_fraction: float = 0.6,
    explain: bool = True,
    split: str = "stratified",
    seed: int = 0,
) -> CaseStudyResult:
    """Run the case study on ``load_hydraulic`` output (or a stand-in of the same shape).

    ``design="all_optimal"`` uses cycles with every component optimal as Phase I.
    ``design="per_component"`` judges each component separately (see
    :func:`qualml.datasets.component_scenarios`). ``"auto"`` picks all_optimal only
    when it leaves at least ``max(50, 2 * features)`` Phase I cycles; on the real
    rig it does not, so auto picks per_component.
    """
    from ..datasets.scenarios import HYDRAULIC_OPTIMAL, component_scenarios

    if design not in ("auto", "all_optimal", "per_component"):
        raise ValueError("design must be 'auto', 'all_optimal' or 'per_component'")
    notes: list[str] = []
    dets = dict(detectors) if detectors is not None else default_detectors(alpha)
    if design in ("auto", "all_optimal"):
        try:
            scen = hydraulic_scenarios(
                features, conditions, phase1_fraction=phase1_fraction, split=split, seed=seed
            )
        except ValueError as exc:
            if design == "all_optimal":
                raise
            scen = None
            notes.append(f"all-optimal design not possible ({exc}); judged per component.")
        if design == "auto" and scen is not None:
            need = max(50, 2 * scen.phase1.shape[1])
            if len(scen.phase1) < need:
                notes.append(
                    f"Only {len(scen.phase1)} Phase I cycles have all components optimal "
                    f"(need {need}), so each component is judged on its own."
                )
                scen = None
        if scen is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                rates = _score(scen, dets, "", notes)
                expl = _explain(scen, alpha, notes) if explain else pd.DataFrame()
            return CaseStudyResult("all_optimal", scen.counts, rates, expl, notes, scen.dropped)

    all_rates, all_counts, all_expl, dropped = [], [], [], {}
    for comp in HYDRAULIC_OPTIMAL:
        scen = component_scenarios(
            features, conditions, comp, phase1_fraction=phase1_fraction, split=split, seed=seed
        )
        dropped = scen.dropped
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            all_rates.append(_score(scen, dets, comp, notes))
            if explain:
                all_expl.append(_explain(scen, alpha, notes))
        all_counts.append(scen.counts)
    expl = pd.concat(all_expl, ignore_index=True) if all_expl else pd.DataFrame()
    return CaseStudyResult(
        "per_component",
        pd.concat(all_counts, ignore_index=True),
        pd.concat(all_rates),
        expl,
        notes,
        dropped,
    )


def _demo() -> None:  # pragma: no cover
    from ..datasets import make_hydraulic_standin

    f, c = make_hydraulic_standin()
    print(run_hydraulic_case_study(f, c).to_markdown())


if __name__ == "__main__":  # pragma: no cover
    np.seterr(all="ignore")
    _demo()
