"""Shewhart control charts for variables and attributes.

Each chart comes in two forms:

* a ``*_limits`` function that takes summary statistics (for example x-double-bar,
  R-bar and n) and returns the limits. Use it to check a textbook example or to
  set Phase II limits from a known baseline.
* a chart function that takes raw data, computes the statistics and limits,
  applies run rules, and returns a :class:`ControlChartResult`.

Phase I / Phase II
------------------
``baseline`` picks the subgroups used to estimate the limits (Phase I). The
limits are then applied to every subgroup, and ``points["phase"]`` marks each
row ``"I"`` or ``"II"``. ``baseline`` may be ``None`` (all subgroups), an int k
(the first k), a slice, a boolean mask, or a list of subgroup labels. Supplying
standard values (``mu``/``sigma``, ``p0``, ``c0``, ``u0``) skips estimation.

Run rules
---------
Location and attribute panels get the full ruleset you choose. Dispersion
panels (R, S, MR) get only the beyond-limits rule by default, because their
limits are asymmetric and, for MR, consecutive points are correlated, so zone
and run tests have the wrong false-alarm rates. Pass ``rules_on_dispersion=True``
to apply the full set anyway.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from .constants import c4 as _c4
from .constants import chart_constants
from .result import ChartLimits, ControlChartResult
from .rules import check_rules, resolve_rules

__all__ = [
    "xbar_r",
    "xbar_s",
    "imr",
    "p_chart",
    "np_chart",
    "c_chart",
    "u_chart",
    "xbar_r_limits",
    "xbar_s_limits",
    "imr_limits",
    "p_limits",
    "np_limits",
    "c_limits",
    "u_limits",
]

Rules = str | Iterable[str] | None


# =============================================================================
# Limits from summary statistics
# =============================================================================


def xbar_r_limits(
    xbarbar: float | None = None,
    rbar: float | None = None,
    n: int = 5,
    *,
    mu: float | None = None,
    sigma: float | None = None,
) -> dict[str, ChartLimits]:
    """X-bar and R chart limits.

    Estimated: X-bar = xbarbar +/- A2*rbar; R: [D3*rbar, D4*rbar].
    Standard given (``sigma``): X-bar = mu +/- A*sigma; R: CL d2*sigma, [D1*sigma, D2*sigma].
    """
    k = chart_constants(n)
    if "A2" not in k:
        raise ValueError("X-bar/R needs 2 <= n <= 25; use X-bar/S for larger subgroups")
    center = mu if mu is not None else xbarbar
    if center is None:
        raise ValueError("give xbarbar (estimated) or mu (standard)")
    if sigma is not None:
        half = k["A"] * sigma
        r = ChartLimits("r", k["d2"] * sigma, k["D1"] * sigma, k["D2"] * sigma)
    else:
        if rbar is None:
            raise ValueError("give rbar (estimated) or sigma (standard)")
        half = k["A2"] * rbar
        r = ChartLimits("r", rbar, k["D3"] * rbar, k["D4"] * rbar)
    return {"xbar": ChartLimits("xbar", center, center - half, center + half), "r": r}


def xbar_s_limits(
    xbarbar: float | None = None,
    sbar: float | None = None,
    n: int | Sequence[int] = 5,
    *,
    mu: float | None = None,
    sigma: float | None = None,
) -> dict[str, ChartLimits]:
    """X-bar and S chart limits; ``n`` may be an array for unequal subgroup sizes.

    Estimated: X-bar = xbarbar +/- A3(n)*sbar; S: CL sbar, [B3(n)*sbar, B4(n)*sbar].
    Standard given: X-bar = mu +/- A(n)*sigma; S: CL c4(n)*sigma, [B5(n)*sigma, B6(n)*sigma].
    """
    n_arr = np.atleast_1d(np.asarray(n))
    scalar = np.ndim(n) == 0
    ks = [chart_constants(int(v)) for v in n_arr]

    def col(name: str) -> np.ndarray:
        return np.array([k[name] for k in ks])

    center = mu if mu is not None else xbarbar
    if center is None:
        raise ValueError("give xbarbar (estimated) or mu (standard)")
    if sigma is not None:
        half = col("A") * sigma
        s_cl, s_lcl, s_ucl = col("c4") * sigma, col("B5") * sigma, col("B6") * sigma
    else:
        if sbar is None:
            raise ValueError("give sbar (estimated) or sigma (standard)")
        half = col("A3") * sbar
        s_cl, s_lcl, s_ucl = np.full(len(ks), float(sbar)), col("B3") * sbar, col("B4") * sbar
    c_arr = np.full(len(ks), float(center))
    out = {
        "xbar": ChartLimits("xbar", c_arr, c_arr - half, c_arr + half),
        "s": ChartLimits("s", s_cl, s_lcl, s_ucl),
    }
    if scalar:
        out = {
            k: ChartLimits(v.chart, float(v.cl[0]), float(v.lcl[0]), float(v.ucl[0]))
            for k, v in out.items()
        }
    return out


def imr_limits(
    xbar: float | None = None,
    mrbar: float | None = None,
    *,
    mu: float | None = None,
    sigma: float | None = None,
) -> dict[str, ChartLimits]:
    """Individuals and moving range (span 2) limits.

    Estimated: I = xbar +/- 3*mrbar/d2(2) (= 2.66*mrbar); MR: [0, D4(2)*mrbar] (= 3.267*mrbar).
    Standard given: I = mu +/- 3*sigma; MR: CL d2(2)*sigma, [0, D2(2)*sigma].
    """
    k = chart_constants(2)
    center = mu if mu is not None else xbar
    if center is None:
        raise ValueError("give xbar (estimated) or mu (standard)")
    if sigma is not None:
        half = 3.0 * sigma
        mr = ChartLimits("mr", k["d2"] * sigma, k["D1"] * sigma, k["D2"] * sigma)
    else:
        if mrbar is None:
            raise ValueError("give mrbar (estimated) or sigma (standard)")
        half = 3.0 * mrbar / k["d2"]
        mr = ChartLimits("mr", mrbar, k["D3"] * mrbar, k["D4"] * mrbar)
    return {"i": ChartLimits("i", center, center - half, center + half), "mr": mr}


def _vec_or_scalar(a: np.ndarray, scalar: bool):
    return float(a[0]) if scalar else a


def p_limits(pbar: float, n: int | Sequence[int]) -> ChartLimits:
    """p chart: pbar +/- 3*sqrt(pbar(1-pbar)/n), clipped to [0, 1]. ``n`` may vary."""
    if not 0 <= pbar <= 1:
        raise ValueError("pbar must be in [0, 1]")
    scalar = np.ndim(n) == 0
    n_arr = np.atleast_1d(np.asarray(n, dtype=float))
    half = 3.0 * np.sqrt(pbar * (1 - pbar) / n_arr)
    cl = np.full_like(n_arr, pbar)
    return ChartLimits(
        "p",
        _vec_or_scalar(cl, scalar),
        _vec_or_scalar(np.maximum(0.0, pbar - half), scalar),
        _vec_or_scalar(np.minimum(1.0, pbar + half), scalar),
    )


def np_limits(pbar: float, n: int) -> ChartLimits:
    """np chart: n*pbar +/- 3*sqrt(n*pbar(1-pbar)), LCL clipped at 0 (constant n)."""
    if not 0 <= pbar <= 1:
        raise ValueError("pbar must be in [0, 1]")
    cl = n * pbar
    half = 3.0 * math.sqrt(n * pbar * (1 - pbar))
    return ChartLimits("np", cl, max(0.0, cl - half), min(float(n), cl + half))


def c_limits(cbar: float) -> ChartLimits:
    """c chart: cbar +/- 3*sqrt(cbar), LCL clipped at 0."""
    if cbar < 0:
        raise ValueError("cbar must be >= 0")
    half = 3.0 * math.sqrt(cbar)
    return ChartLimits("c", cbar, max(0.0, cbar - half), cbar + half)


def u_limits(ubar: float, n: float | Sequence[float]) -> ChartLimits:
    """u chart: ubar +/- 3*sqrt(ubar/n), LCL clipped at 0. ``n`` (inspection units) may vary."""
    if ubar < 0:
        raise ValueError("ubar must be >= 0")
    scalar = np.ndim(n) == 0
    n_arr = np.atleast_1d(np.asarray(n, dtype=float))
    half = 3.0 * np.sqrt(ubar / n_arr)
    cl = np.full_like(n_arr, ubar)
    return ChartLimits(
        "u",
        _vec_or_scalar(cl, scalar),
        _vec_or_scalar(np.maximum(0.0, ubar - half), scalar),
        _vec_or_scalar(ubar + half, scalar),
    )


# =============================================================================
# Input handling
# =============================================================================


def _subgroups(data: Any, value: str | None, subgroup: str | None) -> tuple[list, list[np.ndarray]]:
    """Return (labels, list of 1-D arrays with NaN dropped) from long or wide input."""
    if isinstance(data, pd.DataFrame) and value is not None:
        if subgroup is None:
            raise ValueError("long-format data needs both value= and subgroup=")
        groups = data.groupby(subgroup, sort=False)[value]
        labels = list(groups.groups.keys())
        arrays = [np.asarray(groups.get_group(g), dtype=float) for g in labels]
    elif isinstance(data, pd.DataFrame):
        labels = list(data.index)
        arrays = [np.asarray(row, dtype=float) for row in data.to_numpy(dtype=float)]
    else:
        try:
            arr = np.asarray(data, dtype=float)
        except ValueError:  # ragged list of lists: unequal subgroup sizes
            arr = None
        if arr is None:
            arrays = [np.atleast_1d(np.asarray(row, dtype=float)) for row in data]
        elif arr.ndim == 2:
            arrays = list(arr)
        else:
            raise ValueError(
                "wide data must be 2-D (one row per subgroup); "
                "for long data pass a DataFrame with value= and subgroup="
            )
        labels = list(range(1, len(arrays) + 1))
    arrays = [a[np.isfinite(a)] for a in arrays]
    if len(arrays) < 2:
        raise ValueError("need at least 2 subgroups")
    return labels, arrays


def _series(x: Any, data: pd.DataFrame | None, name: str) -> pd.Series:
    if data is not None and isinstance(x, str):
        s = data[x]
    elif isinstance(x, pd.Series):
        s = x
    else:
        idx = data.index if data is not None else None
        arr = np.asarray(x, dtype=float)
        if arr.ndim == 0 and idx is not None:
            arr = np.full(len(idx), float(arr))
        s = pd.Series(np.atleast_1d(arr), index=idx if np.ndim(arr) else None)
    s = pd.to_numeric(s, errors="raise").astype(float)
    if s.isna().any():
        raise ValueError(f"{name} contains missing values; drop those subgroups first")
    if (s < 0).any():
        raise ValueError(f"{name} must be non-negative")
    return s


def _baseline_mask(baseline: Any, labels: Sequence, m: int, minimum: int = 2) -> np.ndarray:
    if baseline is None:
        mask = np.ones(m, dtype=bool)
    elif isinstance(baseline, (int, np.integer)) and not isinstance(baseline, bool):
        mask = np.zeros(m, dtype=bool)
        mask[: int(baseline)] = True
    elif isinstance(baseline, slice):
        mask = np.zeros(m, dtype=bool)
        mask[baseline] = True
    else:
        b = np.asarray(baseline)
        if b.dtype == bool:
            if len(b) != m:
                raise ValueError(f"boolean baseline has length {len(b)}, expected {m}")
            mask = b.copy()
        else:
            wanted = set(b.tolist())
            mask = np.array([lab in wanted for lab in labels], dtype=bool)
    if mask.sum() < minimum:
        raise ValueError(f"baseline selects {int(mask.sum())} subgroups; need at least {minimum}")
    return mask


def _split_rules(
    rules: Rules, rules_on_dispersion: bool
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    full = resolve_rules(rules)
    disp = full if rules_on_dispersion else tuple(r for r in full if r in ("N1", "WE1"))
    return full, disp


def _panel(
    chart: str,
    labels: Sequence,
    n: np.ndarray,
    values: np.ndarray,
    lim: ChartLimits,
    phase_mask: np.ndarray,
    rule_ids: tuple[str, ...],
) -> pd.DataFrame:
    m = len(values)
    cl = np.broadcast_to(np.asarray(lim.cl, dtype=float), (m,)).copy()
    lcl = np.broadcast_to(np.asarray(lim.lcl, dtype=float), (m,)).copy()
    ucl = np.broadcast_to(np.asarray(lim.ucl, dtype=float), (m,)).copy()
    flags = check_rules(values, cl, ucl, lcl, rules=rule_ids)
    beyond = np.isfinite(values) & ((values > ucl) | (values < lcl))
    viol = (
        [",".join(c for c in flags.columns if flags.iloc[i][c]) for i in range(m)]
        if len(flags.columns)
        else [""] * m
    )
    return pd.DataFrame(
        {
            "chart": chart,
            "subgroup": list(labels),
            "n": n,
            "value": values,
            "cl": cl,
            "lcl": lcl,
            "ucl": ucl,
            "phase": np.where(phase_mask, "I", "II"),
            "beyond_limits": beyond,
            "violations": viol,
        }
    )


def _assemble(
    kind: str,
    panels: list[tuple[pd.DataFrame, str, tuple[str, ...]]],
    n_baseline: int,
    sigma_hat: float | None,
    extras: dict[str, Any] | None = None,
) -> ControlChartResult:
    points = pd.concat([p for p, _, _ in panels], ignore_index=True)
    rows = []
    for p, method, _ in panels:
        vary = not (
            np.allclose(p["lcl"], p["lcl"].iloc[0], equal_nan=True)
            and np.allclose(p["ucl"], p["ucl"].iloc[0], equal_nan=True)
            and np.allclose(p["cl"], p["cl"].iloc[0], equal_nan=True)
        )
        rows.append(
            {
                "chart": p["chart"].iloc[0],
                "cl": np.nan if vary else p["cl"].iloc[0],
                "lcl": np.nan if vary else p["lcl"].iloc[0],
                "ucl": np.nan if vary else p["ucl"].iloc[0],
                "limits_vary": vary,
                "method": method,
                "baseline_subgroups": n_baseline,
            }
        )
    limits = pd.DataFrame(rows).set_index("chart")
    rules = {p["chart"].iloc[0]: r for p, _, r in panels}
    return ControlChartResult(
        kind=kind,
        points=points,
        limits=limits,
        rules=rules,
        sigma_hat=sigma_hat,
        extras=extras or {},
    )


# =============================================================================
# Variables charts
# =============================================================================


def xbar_r(
    data: Any,
    value: str | None = None,
    subgroup: str | None = None,
    *,
    mu: float | None = None,
    sigma: float | None = None,
    baseline: Any = None,
    rules: Rules = "nelson",
    rules_on_dispersion: bool = False,
) -> ControlChartResult:
    """X-bar and R chart (equal subgroup sizes, 2 <= n <= 25).

    ``data`` is either wide (2-D array or DataFrame, one row per subgroup) or long
    (DataFrame with ``value=`` and ``subgroup=`` column names).
    """
    labels, groups = _subgroups(data, value, subgroup)
    sizes = np.array([len(g) for g in groups])
    if len(set(sizes)) != 1:
        raise ValueError(
            f"X-bar/R needs equal subgroup sizes, got {sorted(set(sizes))}; use xbar_s"
        )
    n = int(sizes[0])
    xbar = np.array([g.mean() for g in groups])
    rng = np.array([g.max() - g.min() for g in groups])
    mask = _baseline_mask(baseline, labels, len(groups))
    xbb = float(xbar[mask].mean())
    rbar = float(rng[mask].mean())
    lim = xbar_r_limits(xbb, rbar, n, mu=mu, sigma=sigma)
    k = chart_constants(n)
    sigma_hat = float(sigma) if sigma is not None else rbar / k["d2"]
    full, disp = _split_rules(rules, rules_on_dispersion)
    method = "standard given" if sigma is not None else "R-bar/d2"
    panels = [
        (_panel("xbar", labels, sizes, xbar, lim["xbar"], mask, full), method, full),
        (_panel("r", labels, sizes, rng, lim["r"], mask, disp), method, disp),
    ]
    return _assemble("xbar_r", panels, int(mask.sum()), sigma_hat)


def xbar_s(
    data: Any,
    value: str | None = None,
    subgroup: str | None = None,
    *,
    mu: float | None = None,
    sigma: float | None = None,
    baseline: Any = None,
    rules: Rules = "nelson",
    rules_on_dispersion: bool = False,
) -> ControlChartResult:
    """X-bar and S chart. Subgroup sizes may differ (n >= 2 each).

    Equal n: sbar is the mean of subgroup standard deviations. Unequal n: sbar is
    the pooled estimate sqrt(sum((n_i-1)s_i^2) / sum(n_i-1)) and limits use
    A3, B3, B4 at each n_i (Montgomery, sec. 6.3.2). xbarbar is the n-weighted mean.
    """
    labels, groups = _subgroups(data, value, subgroup)
    sizes = np.array([len(g) for g in groups])
    if sizes.min() < 2:
        raise ValueError("every subgroup needs at least 2 observations for an S chart")
    xbar = np.array([g.mean() for g in groups])
    s = np.array([g.std(ddof=1) for g in groups])
    mask = _baseline_mask(baseline, labels, len(groups))
    nb = sizes[mask]
    xbb = float((nb * xbar[mask]).sum() / nb.sum())
    equal = len(set(sizes)) == 1
    if equal:
        sbar = float(s[mask].mean())
        sigma_est = sbar / _c4(int(sizes[0]))
    else:
        sbar = float(math.sqrt(((nb - 1) * s[mask] ** 2).sum() / (nb - 1).sum()))
        sigma_est = sbar / _c4(int((nb - 1).sum()) + 1)
    lim = xbar_s_limits(xbb, sbar, sizes if not equal else int(sizes[0]), mu=mu, sigma=sigma)
    sigma_hat = float(sigma) if sigma is not None else sigma_est
    full, disp = _split_rules(rules, rules_on_dispersion)
    if sigma is not None:
        method = "standard given"
    else:
        method = "s-bar/c4" if equal else "pooled s"
    panels = [
        (_panel("xbar", labels, sizes, xbar, lim["xbar"], mask, full), method, full),
        (_panel("s", labels, sizes, s, lim["s"], mask, disp), method, disp),
    ]
    return _assemble("xbar_s", panels, int(mask.sum()), sigma_hat)


def imr(
    data: Any,
    value: str | None = None,
    *,
    mu: float | None = None,
    sigma: float | None = None,
    baseline: Any = None,
    rules: Rules = "nelson",
    rules_on_dispersion: bool = False,
) -> ControlChartResult:
    """Individuals and moving range (span 2) chart.

    ``data`` is a 1-D sequence or Series, or a DataFrame with ``value=``. Labels
    come from the index. MR-bar uses only moving ranges whose two points are both
    in the baseline. The first MR point is NaN and is never flagged.
    """
    if isinstance(data, pd.DataFrame):
        if value is None:
            raise ValueError("DataFrame input needs value=")
        series = data[value]
    elif isinstance(data, pd.Series):
        series = data
    else:
        series = pd.Series(np.asarray(data, dtype=float), index=range(1, len(data) + 1))
    x = series.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("individuals data contains missing values; drop them first")
    labels = list(series.index)
    m = len(x)
    mask = _baseline_mask(baseline, labels, m, minimum=3)
    mr = np.concatenate([[np.nan], np.abs(np.diff(x))])
    pair = np.concatenate([[False], mask[1:] & mask[:-1]])
    if pair.sum() < 1:
        raise ValueError("baseline must contain at least two consecutive observations")
    xb = float(x[mask].mean())
    mrbar = float(mr[pair].mean())
    lim = imr_limits(xb, mrbar, mu=mu, sigma=sigma)
    sigma_hat = float(sigma) if sigma is not None else mrbar / chart_constants(2)["d2"]
    full, disp = _split_rules(rules, rules_on_dispersion)
    method = "standard given" if sigma is not None else "MR-bar/d2"
    ones = np.ones(m, dtype=int)
    panels = [
        (_panel("i", labels, ones, x, lim["i"], mask, full), method, full),
        (_panel("mr", labels, ones * 2, mr, lim["mr"], mask, disp), method, disp),
    ]
    panels[1][0].loc[0, "n"] = 1
    return _assemble("imr", panels, int(mask.sum()), sigma_hat)


# =============================================================================
# Attribute charts
# =============================================================================


def p_chart(
    defectives: Any,
    sample_size: Any,
    *,
    data: pd.DataFrame | None = None,
    p0: float | None = None,
    baseline: Any = None,
    rules: Rules = "nelson",
) -> ControlChartResult:
    """Fraction nonconforming (p) chart; sample sizes may vary.

    ``defectives`` and ``sample_size`` are arrays, Series, or column names in
    ``data``; ``sample_size`` may be a single number. pbar = sum(d)/sum(n) over
    the baseline, or ``p0`` if given.
    """
    d = _series(defectives, data, "defectives")
    n = _series(sample_size, data, "sample_size")
    if len(n) == 1 and len(d) > 1:
        n = pd.Series(np.full(len(d), n.iloc[0]), index=d.index)
    if len(n) != len(d):
        raise ValueError("defectives and sample_size have different lengths")
    if (d.to_numpy() > n.to_numpy()).any():
        raise ValueError("defectives cannot exceed sample_size")
    labels = _labels(d)
    mask = _baseline_mask(baseline, labels, len(d))
    pbar = (
        float(p0) if p0 is not None else float(d.to_numpy()[mask].sum() / n.to_numpy()[mask].sum())
    )
    lim = p_limits(pbar, n.to_numpy())
    full, _ = _split_rules(rules, False)
    panel = _panel("p", labels, n.to_numpy(), d.to_numpy() / n.to_numpy(), lim, mask, full)
    method = "standard given" if p0 is not None else "sum(d)/sum(n)"
    return _assemble("p", [(panel, method, full)], int(mask.sum()), None)


def np_chart(
    defectives: Any,
    sample_size: int,
    *,
    data: pd.DataFrame | None = None,
    p0: float | None = None,
    baseline: Any = None,
    rules: Rules = "nelson",
) -> ControlChartResult:
    """Number nonconforming (np) chart; ``sample_size`` must be one constant n."""
    d = _series(defectives, data, "defectives")
    if np.ndim(sample_size) != 0:
        sizes = set(np.asarray(sample_size).tolist())
        if len(sizes) != 1:
            raise ValueError("np chart needs a constant sample size; use p_chart for varying n")
        sample_size = sizes.pop()
    n = int(sample_size)
    if (d > n).any():
        raise ValueError("defectives cannot exceed sample_size")
    labels = _labels(d)
    mask = _baseline_mask(baseline, labels, len(d))
    pbar = float(p0) if p0 is not None else float(d.to_numpy()[mask].sum() / (n * mask.sum()))
    lim = np_limits(pbar, n)
    full, _ = _split_rules(rules, False)
    panel = _panel("np", labels, np.full(len(d), n), d.to_numpy(), lim, mask, full)
    method = "standard given" if p0 is not None else "sum(d)/(m*n)"
    return _assemble("np", [(panel, method, full)], int(mask.sum()), None)


def c_chart(
    defects: Any,
    *,
    data: pd.DataFrame | None = None,
    c0: float | None = None,
    baseline: Any = None,
    rules: Rules = "nelson",
) -> ControlChartResult:
    """Count of nonconformities (c) chart, constant inspection unit."""
    c = _series(defects, data, "defects")
    labels = _labels(c)
    mask = _baseline_mask(baseline, labels, len(c))
    cbar = float(c0) if c0 is not None else float(c.to_numpy()[mask].mean())
    lim = c_limits(cbar)
    full, _ = _split_rules(rules, False)
    panel = _panel("c", labels, np.ones(len(c)), c.to_numpy(), lim, mask, full)
    method = "standard given" if c0 is not None else "mean(c)"
    return _assemble("c", [(panel, method, full)], int(mask.sum()), None)


def u_chart(
    defects: Any,
    units: Any,
    *,
    data: pd.DataFrame | None = None,
    u0: float | None = None,
    baseline: Any = None,
    rules: Rules = "nelson",
) -> ControlChartResult:
    """Nonconformities per unit (u) chart; ``units`` (inspection units) may vary."""
    c = _series(defects, data, "defects")
    n = _series(units, data, "units")
    if len(n) == 1 and len(c) > 1:
        n = pd.Series(np.full(len(c), n.iloc[0]), index=c.index)
    if len(n) != len(c):
        raise ValueError("defects and units have different lengths")
    if (n <= 0).any():
        raise ValueError("units must be positive")
    labels = _labels(c)
    mask = _baseline_mask(baseline, labels, len(c))
    ubar = (
        float(u0) if u0 is not None else float(c.to_numpy()[mask].sum() / n.to_numpy()[mask].sum())
    )
    lim = u_limits(ubar, n.to_numpy())
    full, _ = _split_rules(rules, False)
    panel = _panel("u", labels, n.to_numpy(), c.to_numpy() / n.to_numpy(), lim, mask, full)
    method = "standard given" if u0 is not None else "sum(c)/sum(n)"
    return _assemble("u", [(panel, method, full)], int(mask.sum()), None)


def _labels(s: pd.Series) -> list:
    if isinstance(s.index, pd.RangeIndex) and s.index.start == 0:
        return list(range(1, len(s) + 1))
    return list(s.index)
