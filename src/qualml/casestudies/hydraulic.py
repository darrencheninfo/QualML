"""SPC versus ML on the UCI hydraulic test rig.

Question: on per-cycle sensor features, which detectors flag each degraded
component (cooler, valve, pump leakage, accumulator), at what false-alarm cost,
and do their explanations point at a sensor an engineer would check?

Design (see ``qualml.datasets.scenarios`` and the project's data card):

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
    scenarios: CycleScenarios
    rates: pd.DataFrame  # rows: healthy_holdout + each fault set, cols: detectors
    explanations: pd.DataFrame  # top variable per (detector, fault set)
    notes: list[str]

    def to_markdown(self) -> str:
        lines = ["# Hydraulic rig: SPC versus ML", ""]
        lines += ["## Data used", "", _md(self.scenarios.counts, index=False), ""]
        lines += [
            f"Dropped: {self.scenarios.dropped.get('unstable', 0)} unstable cycles, "
            f"{self.scenarios.dropped.get('multi_fault', 0)} cycles with more than one "
            "degraded component.",
            "",
            "## Alarm rates",
            "",
            "Row `healthy_holdout` is the false-alarm rate; every other row is a detection rate.",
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


def _explain(scen: CycleScenarios, alpha: float) -> pd.DataFrame:
    from ..ml import IsolationForestDetector, PCADetector
    from ..monitoring import hotelling_t2

    rows = []
    models = {
        "PCA SPE": PCADetector(n_components=0.9, false_alarm_rate=alpha),
        "Isolation Forest": IsolationForestDetector(false_alarm_rate=alpha),
    }
    fitted = {k: m.fit(scen.phase1) for k, m in models.items()}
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
        # Hotelling T2 contributions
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


def run_hydraulic_case_study(
    features: pd.DataFrame,
    conditions: pd.DataFrame,
    *,
    alpha: float = 0.01,
    detectors: Mapping[str, Any] | None = None,
    phase1_fraction: float = 0.6,
    explain: bool = True,
) -> CaseStudyResult:
    """Run the case study on ``load_hydraulic`` output (or a stand-in of the same shape)."""
    scen = hydraulic_scenarios(features, conditions, phase1_fraction=phase1_fraction)
    notes = []
    m, p = scen.phase1.shape
    if m < 10 * p:
        notes.append(
            f"Phase I has {m} healthy cycles for {p} features (under 10 per feature), so "
            "covariance-based limits (T2, PCA) are noisy; read small differences with care."
        )
    if m * 0.3 * alpha < 1:
        notes.append(
            f"ML thresholds come from about {int(m * 0.3)} held-out Phase I cycles, too few "
            f"to resolve a {alpha:g} false-alarm budget; their realized healthy alarm rate "
            "is the number to trust."
        )
    dets = dict(detectors) if detectors is not None else default_detectors(alpha)
    sets = {"healthy_holdout": scen.healthy_holdout}
    sets.update({_label(k): v for k, v in scen.faults.items()})
    usable = {}
    for name, det in dets.items():
        try:
            det(scen.phase1, scen.healthy_holdout.iloc[:2])
            usable[name] = det
        except ValueError as exc:
            notes.append(f"{name} skipped: {exc}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rates = detection_table(usable, scen.phase1, sets)
        expl = _explain(scen, alpha) if explain else pd.DataFrame()
    rates.index.name = "set"
    sizes = pd.Series({k: len(v) for k, v in sets.items()}, name="cycles")
    rates.insert(0, "cycles", sizes)
    return CaseStudyResult(scen, rates, expl, notes)


def _demo() -> None:  # pragma: no cover
    from ..datasets import make_hydraulic_standin

    f, c = make_hydraulic_standin()
    print(run_hydraulic_case_study(f, c).to_markdown())


if __name__ == "__main__":  # pragma: no cover
    np.seterr(all="ignore")
    _demo()
