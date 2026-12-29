"""Run-level metrics, ARL simulation and ARL calibration."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "Run",
    "Detector",
    "first_alarm",
    "run_length",
    "score_run",
    "evaluate",
    "summarize",
    "estimate_arl",
    "calibrate_arl",
    "detection_table",
]

Detector = Callable[[Any, Any], np.ndarray]
StreamFactory = Callable[[np.random.Generator], Any]


@dataclass(frozen=True)
class Run:
    """One monitoring scenario: in-control Phase I data, a stream, and the fault start.

    ``fault_start`` is the 0-based row of ``stream`` where the fault begins, or
    None for an in-control stream (every alarm is then a false alarm).
    """

    phase1: Any
    stream: Any
    fault_start: int | None
    label: str = "run"
    meta: dict[str, Any] = field(default_factory=dict)


def _flags(x: Any) -> np.ndarray:
    f = np.asarray(x, dtype=bool)
    if f.ndim != 1:
        raise ValueError("a detector must return a 1-D array of alarm flags")
    return f


def first_alarm(flags: Any, start: int = 0) -> int | None:
    """Index of the first alarm at or after ``start``, or None."""
    f = _flags(flags)
    hits = np.flatnonzero(f[start:])
    return int(hits[0]) + start if len(hits) else None


def run_length(flags: Any) -> int | None:
    """Number of points up to and including the first alarm (1-based), or None."""
    i = first_alarm(flags)
    return None if i is None else i + 1


def score_run(flags: Any, fault_start: int | None) -> dict[str, Any]:
    """Metrics for one run's alarm flags."""
    f = _flags(flags)
    n = len(f)
    pre = f if fault_start is None else f[:fault_start]
    out: dict[str, Any] = {
        "n_points": n,
        "pre_fault_points": len(pre),
        "false_alarms": int(pre.sum()),
        "false_alarm_rate": float(pre.mean()) if len(pre) else math.nan,
        "first_false_alarm": first_alarm(pre) if len(pre) else None,
    }
    if fault_start is None:
        out.update(detected=False, delay=math.nan, post_fault_alarm_rate=math.nan)
    else:
        if not 0 <= fault_start < n:
            raise ValueError(f"fault_start={fault_start} is outside the stream of length {n}")
        hit = first_alarm(f, fault_start)
        out.update(
            detected=hit is not None,
            delay=(hit - fault_start) if hit is not None else math.nan,
            post_fault_alarm_rate=float(f[fault_start:].mean()),
        )
    return out


def evaluate(detectors: Mapping[str, Detector], runs: Iterable[Run]) -> pd.DataFrame:
    """Apply every detector to every run; one row per (detector, run)."""
    rows = []
    for run in runs:
        for name, det in detectors.items():
            flags = _flags(det(run.phase1, run.stream))
            if len(flags) != len(run.stream):
                raise ValueError(
                    f"detector {name!r} returned {len(flags)} flags for a stream of "
                    f"{len(run.stream)} rows"
                )
            rows.append({"detector": name, "run": run.label, **score_run(flags, run.fault_start)})
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Per-detector summary of :func:`evaluate` output.

    ``mean_delay`` and ``median_delay`` use detected runs only; read them with
    ``detection_rate`` beside them.
    """
    g = results.groupby("detector", sort=False)
    out = pd.DataFrame(
        {
            "runs": g.size(),
            "detection_rate": g["detected"].mean(),
            "mean_delay": g["delay"].mean(),
            "median_delay": g["delay"].median(),
            "false_alarm_rate": g["false_alarms"].sum() / g["pre_fault_points"].sum(),
            "runs_with_false_alarm": g["false_alarms"].apply(lambda s: float((s > 0).mean())),
        }
    )
    return out


def estimate_arl(
    detector: Detector,
    phase1: Any,
    stream_factory: StreamFactory,
    *,
    n_runs: int = 200,
    seed: int | None = 0,
) -> dict[str, float]:
    """Monte Carlo average run length.

    ``stream_factory(rng)`` returns one stream (in control for ARL0, shifted from
    its first row for ARL1). Runs with no alarm are censored at the stream length;
    their count is reported, and when any are censored the ARL is a lower bound,
    so make streams long (several times the target ARL).
    """
    rng = np.random.default_rng(seed)
    lengths = []
    censored = 0
    for _ in range(n_runs):
        stream = stream_factory(rng)
        rl = run_length(detector(phase1, stream))
        if rl is None:
            censored += 1
            rl = len(stream)
        lengths.append(rl)
    arr = np.asarray(lengths, dtype=float)
    return {
        "arl": float(arr.mean()),
        "se": float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else math.nan,
        "sdrl": float(arr.std(ddof=1)) if len(arr) > 1 else math.nan,
        "median_rl": float(np.median(arr)),
        "n_runs": n_runs,
        "censored": censored,
    }


def calibrate_arl(
    make_detector: Callable[[float], Detector],
    bounds: tuple[float, float],
    target_arl: float,
    phase1: Any,
    stream_factory: StreamFactory,
    *,
    n_runs: int = 200,
    tol: float = 0.05,
    max_iter: int = 14,
    seed: int | None = 0,
    increasing: bool = True,
) -> dict[str, Any]:
    """Find a detector parameter that gives the target in-control ARL, by bisection.

    ``make_detector(param)`` builds a detector; ARL0 must move monotonically with
    ``param`` over ``bounds`` (``increasing=True`` if a larger param means fewer
    alarms, as for L, h or a threshold quantile). Each step reuses the same seed so
    the comparison between steps is not swamped by simulation noise.

    Returns the chosen parameter, its ARL estimate and the search history.
    """
    lo, hi = bounds
    history = []

    def arl_at(param: float) -> float:
        est = estimate_arl(make_detector(param), phase1, stream_factory, n_runs=n_runs, seed=seed)
        history.append({"param": param, **est})
        return est["arl"]

    best = None
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        arl = arl_at(mid)
        best = (mid, arl)
        if abs(arl - target_arl) / target_arl <= tol:
            break
        too_many_alarms = arl < target_arl
        if too_many_alarms == increasing:
            lo = mid
        else:
            hi = mid
    assert best is not None
    return {
        "param": best[0],
        "arl": best[1],
        "target_arl": target_arl,
        "history": pd.DataFrame(history),
    }


def detection_table(
    detectors: Mapping[str, Detector],
    phase1: Any,
    sets: Mapping[Any, Any],
) -> pd.DataFrame:
    """Alarm rate of every detector on every labelled set of observations.

    For sets of independent cycles (not a time series), e.g. a held-out healthy
    set (alarm rate = false-alarm rate) and one set per fault (alarm rate =
    detection rate). Rows: set label; columns: detector.
    """
    out: dict[str, dict[Any, float]] = {}
    for name, det in detectors.items():
        col = {}
        for label, data in sets.items():
            flags = _flags(det(phase1, data))
            if len(flags) != len(data):
                raise ValueError(
                    f"detector {name!r} returned {len(flags)} flags for {len(data)} rows"
                )
            col[label] = float(flags.mean()) if len(flags) else math.nan
        out[name] = col
    return pd.DataFrame(out)
