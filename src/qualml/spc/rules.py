"""Run rules (Western Electric and Nelson) for Shewhart control charts.

Zones are measured in units of the chart's own sigma at each point,
``sigma_i = (UCL_i - CL_i) / 3``, so charts with per-point limits (p and u
charts with varying n, X-bar/S with varying n) are handled correctly. For an
attribute chart whose LCL is clamped at zero, the zones are still placed
symmetrically from the UCL side; only rule 1 uses the clamped LCL.

Flagging convention (same as Minitab): a rule flags the point that completes the
pattern, and every later point while the pattern continues. A missing value
breaks every run.

Rule ids
--------
N1  1 point more than 3 sigma from the center line (beyond a control limit)
N2  9 points in a row on the same side of the center line
N3  6 points in a row, all increasing or all decreasing
N4  14 points in a row, alternating up and down
N5  2 of 3 points in a row more than 2 sigma from center, same side
N6  4 of 5 points in a row more than 1 sigma from center, same side
N7  15 points in a row within 1 sigma of center (either side)
N8  8 points in a row more than 1 sigma from center (either side)

WE1 = N1, WE2 = N5, WE3 = N6, WE4 = 8 points in a row on the same side of center.

References: Western Electric Co. (1956), *Statistical Quality Control Handbook*;
Nelson, L. S. (1984), The Shewhart control chart: tests for special causes,
*Journal of Quality Technology*, 16(4), 237-239.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

__all__ = ["RULES", "RULESETS", "resolve_rules", "check_rules"]

RULES: dict[str, str] = {
    "N1": "1 point beyond a 3-sigma control limit",
    "N2": "9 points in a row on the same side of the center line",
    "N3": "6 points in a row, all increasing or all decreasing",
    "N4": "14 points in a row, alternating up and down",
    "N5": "2 of 3 points beyond 2 sigma, same side",
    "N6": "4 of 5 points beyond 1 sigma, same side",
    "N7": "15 points in a row within 1 sigma of the center line",
    "N8": "8 points in a row beyond 1 sigma, either side",
    "WE1": "1 point beyond a 3-sigma control limit",
    "WE2": "2 of 3 points beyond 2 sigma, same side",
    "WE3": "4 of 5 points beyond 1 sigma, same side",
    "WE4": "8 points in a row on the same side of the center line",
}

RULESETS: dict[str, tuple[str, ...]] = {
    "nelson": ("N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8"),
    "western_electric": ("WE1", "WE2", "WE3", "WE4"),
    "limits": ("N1",),
}


def resolve_rules(rules: str | Iterable[str] | None) -> tuple[str, ...]:
    """Turn a ruleset name, a list of rule ids, or None into a tuple of rule ids."""
    if rules is None:
        return ()
    if isinstance(rules, str):
        key = rules.lower().replace("-", "_").replace(" ", "_")
        if key in RULESETS:
            return RULESETS[key]
        rules = [rules]
    out = []
    for r in rules:
        r_up = str(r).upper()
        if r_up not in RULES:
            raise ValueError(
                f"unknown rule {r!r}; use one of {sorted(RULES)} or a ruleset {sorted(RULESETS)}"
            )
        out.append(r_up)
    return tuple(dict.fromkeys(out))


# --- run helpers ----------------------------------------------------------


def _run_length(cond: np.ndarray) -> np.ndarray:
    """Length of the run of True values ending at each index (0 where False)."""
    out = np.zeros(len(cond), dtype=int)
    run = 0
    for i, c in enumerate(cond):
        run = run + 1 if c else 0
        out[i] = run
    return out


def _k_of_m(cond: np.ndarray, valid: np.ndarray, k: int, m: int) -> np.ndarray:
    """Flag i if cond[i] and at least k of the (up to) m consecutive valid points
    ending at i satisfy cond. Near the start of a series, or just after a missing
    value, the window is shorter than m; k hits are still required.
    """
    n = len(cond)
    out = np.zeros(n, dtype=bool)
    valid_run = _run_length(valid)
    for i in range(n):
        w = min(m, valid_run[i])
        if cond[i] and w >= k and cond[i - w + 1 : i + 1].sum() >= k:
            out[i] = True
    return out


def _monotone(diff_sign: np.ndarray, points: int) -> np.ndarray:
    """Flag the end of `points` consecutive values with strictly monotone steps."""
    steps = points - 1
    up = _run_length(diff_sign > 0)
    down = _run_length(diff_sign < 0)
    flags = (up >= steps) | (down >= steps)
    return np.concatenate([[False], flags])


def _alternating(diff_sign: np.ndarray, points: int) -> np.ndarray:
    steps = points - 1
    n = len(diff_sign)
    run = np.zeros(n, dtype=int)
    for i in range(n):
        if diff_sign[i] == 0:
            run[i] = 0
        elif i > 0 and run[i - 1] > 0 and diff_sign[i] == -diff_sign[i - 1]:
            run[i] = run[i - 1] + 1
        else:
            run[i] = 1
    return np.concatenate([[False], run >= steps])


# --- main entry -------------------------------------------------------------


def check_rules(
    values: Sequence[float] | np.ndarray | pd.Series,
    cl: float | Sequence[float] | np.ndarray,
    ucl: float | Sequence[float] | np.ndarray,
    lcl: float | Sequence[float] | np.ndarray | None = None,
    rules: str | Iterable[str] | None = "nelson",
) -> pd.DataFrame:
    """Evaluate run rules on a plotted statistic.

    Parameters
    ----------
    values : plotted statistic, in time order.
    cl, ucl, lcl : center line and control limits, scalar or one per point.
        ``lcl`` defaults to the symmetric limit ``2*cl - ucl``.
    rules : ``"nelson"``, ``"western_electric"``, ``"limits"`` (rule 1 only),
        a list of rule ids such as ``["N1", "N2"]``, or None.

    Returns
    -------
    DataFrame with one boolean column per rule id, indexed like ``values``.
    """
    index = values.index if isinstance(values, pd.Series) else pd.RangeIndex(len(values))
    x = np.asarray(values, dtype=float)
    n = len(x)
    cl_a = np.broadcast_to(np.asarray(cl, dtype=float), (n,))
    ucl_a = np.broadcast_to(np.asarray(ucl, dtype=float), (n,))
    lcl_a = 2 * cl_a - ucl_a if lcl is None else np.broadcast_to(np.asarray(lcl, dtype=float), (n,))
    rule_ids = resolve_rules(rules)

    sigma = (ucl_a - cl_a) / 3.0
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (x - cl_a) / sigma
    valid = np.isfinite(x) & np.isfinite(z)
    zf = np.where(valid, z, 0.0)
    above = valid & (zf > 0)
    below = valid & (zf < 0)

    d = np.diff(np.where(valid, x, np.nan))
    dsign = np.sign(np.nan_to_num(d, nan=0.0)).astype(int)
    # a missing value on either side of a step breaks trends: mark as 0
    dsign[~(valid[1:] & valid[:-1])] = 0

    def beyond_limits() -> np.ndarray:
        return valid & ((x > ucl_a) | (x < lcl_a))

    def same_side(k: int) -> np.ndarray:
        return (_run_length(above) >= k) | (_run_length(below) >= k)

    def k_of_m_beyond(k: int, m: int, zcut: float) -> np.ndarray:
        hi = _k_of_m(valid & (zf > zcut), valid, k, m)
        lo = _k_of_m(valid & (zf < -zcut), valid, k, m)
        return hi | lo

    compute = {
        "N1": beyond_limits,
        "WE1": beyond_limits,
        "N2": lambda: same_side(9),
        "WE4": lambda: same_side(8),
        "N3": lambda: _monotone(dsign, 6),
        "N4": lambda: _alternating(dsign, 14),
        "N5": lambda: k_of_m_beyond(2, 3, 2.0),
        "WE2": lambda: k_of_m_beyond(2, 3, 2.0),
        "N6": lambda: k_of_m_beyond(4, 5, 1.0),
        "WE3": lambda: k_of_m_beyond(4, 5, 1.0),
        "N7": lambda: _run_length(valid & (np.abs(zf) < 1.0)) >= 15,
        "N8": lambda: _run_length(valid & (np.abs(zf) > 1.0)) >= 8,
    }
    flags = {r: np.asarray(compute[r](), dtype=bool) for r in rule_ids}
    return pd.DataFrame(flags, index=index, columns=list(rule_ids), dtype=bool)
