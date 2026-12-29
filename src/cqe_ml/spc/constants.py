"""Control chart constants for subgroup sizes 2 to 25.

Only two quantities are stored: ``d2`` (mean of the relative range W = R / sigma)
and ``d3`` (standard deviation of W) for normal samples. Every other constant is
derived from them, or from ``c4`` (computed exactly with the gamma function), so
the table cannot drift out of internal consistency.

The stored d2/d3 values were computed by numerical integration of the normal
range distribution (see ``tests/spc/test_constants.py``, which recomputes them):

    d2 = integral of [1 - Phi(x)^n - (1 - Phi(x))^n] dx
    E[W^2] = 2 * double integral over x < y of
             [1 - Phi(y)^n - (1 - Phi(x))^n + (Phi(y) - Phi(x))^n] dx dy
    d3 = sqrt(E[W^2] - d2^2)

They agree with the published 3-decimal tables (Montgomery, Appendix VI;
ASTM E2587) to the last printed digit. Published tables round, so a hand
calculation with ``d2 = 1.128`` differs from this library in the 3rd-4th decimal.

Derived constants (Montgomery notation):

    A2 = 3 / (d2 sqrt(n))        X-bar limits from R-bar
    A3 = 3 / (c4 sqrt(n))        X-bar limits from s-bar
    A  = 3 / sqrt(n)             X-bar limits, sigma known
    D3 = max(0, 1 - 3 d3/d2)     R chart LCL factor (R-bar)
    D4 = 1 + 3 d3/d2             R chart UCL factor (R-bar)
    D1 = max(0, d2 - 3 d3)       R chart LCL factor (sigma known)
    D2 = d2 + 3 d3               R chart UCL factor (sigma known)
    B3 = max(0, 1 - 3 sqrt(1 - c4^2) / c4)
    B4 = 1 + 3 sqrt(1 - c4^2) / c4
    B5 = max(0, c4 - 3 sqrt(1 - c4^2))
    B6 = c4 + 3 sqrt(1 - c4^2)
"""

from __future__ import annotations

import math
from functools import cache

import pandas as pd

__all__ = ["c4", "d2", "d3", "chart_constants", "constants_table", "MIN_N", "MAX_N"]

MIN_N = 2
MAX_N = 25

# n: (d2, d3), 6 decimals, from numerical integration (see module docstring).
_D2_D3: dict[int, tuple[float, float]] = {
    2: (1.128379, 0.852503),
    3: (1.692569, 0.888369),
    4: (2.058751, 0.879809),
    5: (2.325929, 0.864083),
    6: (2.534413, 0.848040),
    7: (2.704357, 0.833206),
    8: (2.847201, 0.819832),
    9: (2.970026, 0.807835),
    10: (3.077505, 0.797051),
    11: (3.172873, 0.787315),
    12: (3.258455, 0.778479),
    13: (3.335980, 0.770417),
    14: (3.406763, 0.763024),
    15: (3.471827, 0.756212),
    16: (3.531983, 0.749909),
    17: (3.587884, 0.744052),
    18: (3.640064, 0.738592),
    19: (3.688963, 0.733482),
    20: (3.734950, 0.728687),
    21: (3.778336, 0.724174),
    22: (3.819385, 0.719916),
    23: (3.858323, 0.715887),
    24: (3.895348, 0.712069),
    25: (3.930629, 0.708442),
}


def _check_n(n: int) -> int:
    if isinstance(n, bool) or int(n) != n:
        raise TypeError(f"subgroup size must be an integer, got {n!r}")
    n = int(n)
    if not MIN_N <= n <= MAX_N:
        raise ValueError(
            f"subgroup size n={n} is outside the supported range {MIN_N}..{MAX_N}. "
            "For n > 25 use an X-bar/S chart with c4, which is defined for any n >= 2."
        )
    return n


def c4(n: int) -> float:
    """Unbiasing constant for the sample standard deviation: E[s] = c4 * sigma.

    Exact for any n >= 2: c4 = sqrt(2/(n-1)) * Gamma(n/2) / Gamma((n-1)/2).
    """
    if isinstance(n, bool) or int(n) != n or n < 2:
        raise ValueError(f"c4 needs an integer n >= 2, got {n!r}")
    n = int(n)
    return math.sqrt(2.0 / (n - 1)) * math.exp(math.lgamma(n / 2) - math.lgamma((n - 1) / 2))


def d2(n: int) -> float:
    """Mean of the relative range R/sigma for a normal subgroup of size n (2..25)."""
    return _D2_D3[_check_n(n)][0]


def d3(n: int) -> float:
    """Standard deviation of the relative range R/sigma for a normal subgroup (2..25)."""
    return _D2_D3[_check_n(n)][1]


@cache
def _constants(n: int, s_only: bool) -> tuple[tuple[str, float], ...]:
    c = c4(n)
    sq = math.sqrt(1.0 - c * c)
    out = {
        "n": float(n),
        "A": 3.0 / math.sqrt(n),
        "A3": 3.0 / (c * math.sqrt(n)),
        "c4": c,
        "B3": max(0.0, 1.0 - 3.0 * sq / c),
        "B4": 1.0 + 3.0 * sq / c,
        "B5": max(0.0, c - 3.0 * sq),
        "B6": c + 3.0 * sq,
    }
    if not s_only:
        dd2, dd3 = _D2_D3[n]
        out.update(
            {
                "A2": 3.0 / (dd2 * math.sqrt(n)),
                "d2": dd2,
                "d3": dd3,
                "D1": max(0.0, dd2 - 3.0 * dd3),
                "D2": dd2 + 3.0 * dd3,
                "D3": max(0.0, 1.0 - 3.0 * dd3 / dd2),
                "D4": 1.0 + 3.0 * dd3 / dd2,
            }
        )
    return tuple(out.items())


def chart_constants(n: int) -> dict[str, float]:
    """All control chart constants for subgroup size n.

    For 2 <= n <= 25 every constant is returned. For n > 25 only the
    sigma-known and S-chart constants (A, A3, c4, B3..B6) are returned, because
    range-based charts are not recommended for large subgroups.
    """
    if isinstance(n, bool) or int(n) != n or n < 2:
        raise ValueError(f"subgroup size must be an integer >= 2, got {n!r}")
    n = int(n)
    return dict(_constants(n, s_only=n > MAX_N))


def constants_table(n_max: int = MAX_N) -> pd.DataFrame:
    """The familiar constants table (one row per n), for display or export."""
    rows = [chart_constants(n) for n in range(MIN_N, min(n_max, MAX_N) + 1)]
    cols = ["n", "A", "A2", "A3", "c4", "B3", "B4", "B5", "B6", "d2", "d3", "D1", "D2", "D3", "D4"]
    df = pd.DataFrame(rows)[cols]
    df["n"] = df["n"].astype(int)
    return df.set_index("n")
