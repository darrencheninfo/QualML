"""Turn charts and models into ``detector(phase1, stream) -> flags`` callables."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["chart_detector", "model_detector", "per_variable_shewhart"]


def _frame(x: Any) -> pd.DataFrame:
    if isinstance(x, pd.DataFrame):
        return x.reset_index(drop=True)
    if isinstance(x, pd.Series):
        return x.to_frame().reset_index(drop=True)
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    return pd.DataFrame(arr, columns=[f"x{j + 1}" for j in range(arr.shape[1])])


def chart_detector(
    chart: Callable[..., Any],
    *,
    column: str | None = None,
    multivariate: bool | None = None,
    panels: Iterable[str] | None = None,
    **chart_kwargs: Any,
) -> Callable[[Any, Any], np.ndarray]:
    """Wrap a chart function (``spc.imr``, ``monitoring.ewma``, ``monitoring.cusum``,
    ``monitoring.hotelling_t2`` ...) as a detector.

    Phase I and the stream are joined in time order, the chart is run with
    ``baseline = len(phase1)``, and a stream row alarms when any selected panel
    flags it under the chart's rules. Univariate charts need ``column=`` when the
    data has more than one column.
    """
    if multivariate is None:
        multivariate = getattr(chart, "__name__", "") == "hotelling_t2"
    wanted = set(panels) if panels is not None else None

    def run(phase1: Any, stream: Any) -> np.ndarray:
        p1, st = _frame(phase1), _frame(stream)
        data = pd.concat([p1, st], ignore_index=True)
        data.index = range(1, len(data) + 1)
        if multivariate:
            arg = data if column is None else data[[column]]
        else:
            if column is None:
                if data.shape[1] != 1:
                    raise ValueError("univariate chart on multivariate data: pass column=")
                arg = data.iloc[:, 0]
            else:
                arg = data[column]
        res = chart(arg, baseline=len(p1), **chart_kwargs)
        pts = res.points
        if wanted is not None:
            pts = pts[pts["chart"].isin(wanted)]
        pts = pts[pts["phase"] == "II"]
        hit = (pts["violations"] != "").groupby(pts["subgroup"]).any()
        labels = np.arange(len(p1) + 1, len(data) + 1)
        return hit.reindex(labels, fill_value=False).to_numpy(dtype=bool)

    run.__name__ = f"{getattr(chart, '__name__', 'chart')}_detector"
    return run


def model_detector(factory: Callable[[], Any]) -> Callable[[Any, Any], np.ndarray]:
    """Wrap a model factory, e.g. ``lambda: PCADetector(false_alarm_rate=0.001)``.

    A fresh model is built and fit on each run's Phase I data.
    """

    def run(phase1: Any, stream: Any) -> np.ndarray:
        return np.asarray(factory().fit(_frame(phase1)).flags(_frame(stream)), dtype=bool)

    return run


def per_variable_shewhart(alpha: float = 0.0027) -> Callable[[Any, Any], np.ndarray]:
    """One Shewhart chart per variable, with a Bonferroni-adjusted family-wise rate.

    Each variable gets limits mean +/- z * s from Phase I, with
    z = Phi^-1(1 - alpha / (2p)), and a row alarms if any variable is outside.
    This is the "one chart per sensor" baseline: it controls the overall false
    alarm rate but cannot see a change in how variables move together.
    """
    from statistics import NormalDist

    def run(phase1: Any, stream: Any) -> np.ndarray:
        p1, st = _frame(phase1), _frame(stream)
        st = st[list(p1.columns)]
        mu = p1.mean()
        sd = p1.std(ddof=1).replace(0, np.nan)
        z = NormalDist().inv_cdf(1 - alpha / (2 * p1.shape[1]))
        dev = ((st - mu) / sd).abs()
        return (dev > z).any(axis=1).to_numpy(dtype=bool)

    run.__name__ = "per_variable_shewhart"
    return run
