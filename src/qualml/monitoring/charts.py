"""EWMA, tabular CUSUM and Hotelling T² charts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..spc.charts import _assemble, _baseline_mask, _panel
from ..spc.constants import chart_constants
from ..spc.result import ChartLimits, ControlChartResult

__all__ = ["ewma", "cusum", "hotelling_t2"]


def _univariate(data: Any, value: str | None) -> pd.Series:
    if isinstance(data, pd.DataFrame):
        if value is None:
            raise ValueError("DataFrame input needs value=")
        s = data[value]
    elif isinstance(data, pd.Series):
        s = data
    else:
        arr = np.asarray(data, dtype=float)
        if arr.ndim != 1:
            raise ValueError("expected a 1-D sequence of observations")
        s = pd.Series(arr, index=range(1, len(arr) + 1))
    x = s.astype(float)
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("data contains missing values; drop them first")
    return x


def _mu_sigma(
    x: np.ndarray, mask: np.ndarray, mu: float | None, sigma: float | None
) -> tuple[float, float, str]:
    """Center and sigma from the baseline: mean and MR-bar/d2 (robust to slow drift)."""
    mu_hat = float(x[mask].mean()) if mu is None else float(mu)
    if sigma is not None:
        return mu_hat, float(sigma), "standard given"
    pair = np.concatenate([[False], mask[1:] & mask[:-1]])
    mr = np.abs(np.diff(x))
    if pair.sum() < 1:
        raise ValueError("baseline must contain at least two consecutive observations")
    sigma_hat = float(mr[pair[1:]].mean() / chart_constants(2)["d2"])
    return mu_hat, sigma_hat, "MR-bar/d2"


def ewma(
    data: Any,
    value: str | None = None,
    *,
    lam: float = 0.2,
    L: float = 3.0,
    mu: float | None = None,
    sigma: float | None = None,
    baseline: Any = None,
    steady_state: bool = False,
) -> ControlChartResult:
    """Exponentially weighted moving average chart.

    z_i = lam * x_i + (1 - lam) * z_{i-1}, z_0 = mu. Limits are
    mu +/- L * sigma * sqrt(lam / (2 - lam) * (1 - (1 - lam)^(2i))), or the
    steady-state version without the bracket if ``steady_state=True``.

    ``data`` is individual observations; for subgroup means pass the means and
    ``sigma = sigma_x / sqrt(n)``. Without ``sigma`` it is estimated from the
    baseline as MR-bar/d2. Common designs: lam = 0.05-0.25, L near 2.7-3.0;
    tune L to a target in-control ARL with :func:`qualml.evaluation.calibrate_arl`.
    """
    if not 0 < lam <= 1:
        raise ValueError("lam must be in (0, 1]")
    s = _univariate(data, value)
    x = s.to_numpy()
    labels = list(s.index)
    mask = _baseline_mask(baseline, labels, len(x), minimum=3)
    mu0, sig, method = _mu_sigma(x, mask, mu, sigma)
    z = np.empty_like(x)
    prev = mu0
    for i, xi in enumerate(x):
        prev = lam * xi + (1 - lam) * prev
        z[i] = prev
    i = np.arange(1, len(x) + 1)
    factor = lam / (2 - lam)
    if not steady_state:
        factor = factor * (1 - (1 - lam) ** (2 * i))
    half = L * sig * np.sqrt(factor)
    lim = ChartLimits("ewma", np.full(len(x), mu0), mu0 - half, mu0 + half)
    panel = _panel("ewma", labels, np.ones(len(x), int), z, lim, mask, ("N1",))
    return _assemble(
        "ewma", [(panel, f"{method}, lam={lam}, L={L}", ("N1",))], int(mask.sum()), sig
    )


def cusum(
    data: Any,
    value: str | None = None,
    *,
    k: float = 0.5,
    h: float = 5.0,
    mu: float | None = None,
    sigma: float | None = None,
    baseline: Any = None,
) -> ControlChartResult:
    """Tabular (two-sided) CUSUM.

    C+_i = max(0, x_i - (mu + K) + C+_{i-1}),  C-_i = max(0, (mu - K) - x_i + C-_{i-1}),
    with K = k*sigma and decision interval H = h*sigma. Starts at zero (no FIR).
    k = 0.5 tunes the chart to a 1-sigma shift. Panels ``cusum_hi`` and
    ``cusum_lo`` both plot upward and signal when they exceed H.
    """
    s = _univariate(data, value)
    x = s.to_numpy()
    labels = list(s.index)
    mask = _baseline_mask(baseline, labels, len(x), minimum=3)
    mu0, sig, method = _mu_sigma(x, mask, mu, sigma)
    K, H = k * sig, h * sig
    hi = np.empty_like(x)
    lo = np.empty_like(x)
    cp = cm = 0.0
    for i, xi in enumerate(x):
        cp = max(0.0, xi - (mu0 + K) + cp)
        cm = max(0.0, (mu0 - K) - xi + cm)
        hi[i], lo[i] = cp, cm
    ones = np.ones(len(x), int)
    lim_hi = ChartLimits("cusum_hi", 0.0, np.nan, H)
    lim_lo = ChartLimits("cusum_lo", 0.0, np.nan, H)
    meth = f"{method}, k={k}, h={h}"
    panels = [
        (_panel("cusum_hi", labels, ones, hi, lim_hi, mask, ("N1",)), meth, ("N1",)),
        (_panel("cusum_lo", labels, ones, lo, lim_lo, mask, ("N1",)), meth, ("N1",)),
    ]
    return _assemble("cusum", panels, int(mask.sum()), sig)


def hotelling_t2(
    data: Any,
    columns: list[str] | None = None,
    *,
    baseline: Any = None,
    alpha: float = 0.0027,
) -> ControlChartResult:
    """Hotelling T² chart for individual multivariate observations.

    Mean vector and covariance come from the baseline (Phase I). Limits:

    * baseline points (retrospective):  UCL = (m-1)^2/m * Beta_{1-alpha}(p/2, (m-p-1)/2)
    * later points (Phase II):          UCL = p(m+1)(m-1) / (m(m-p)) * F_{1-alpha}(p, m-p)

    (Tracy, Young & Mason, 1992; Montgomery sec. 11.3.) ``extras["contributions"]``
    holds per-variable terms d_j * (S^-1 d)_j that sum exactly to each T², a quick
    first look at which variables drove a signal. Needs scipy (``qualml[stats]``).
    """
    try:
        from scipy import stats
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("hotelling_t2 needs scipy: pip install 'qualml[stats]'") from exc

    if isinstance(data, pd.DataFrame):
        frame = data[columns] if columns is not None else data.select_dtypes("number")
    else:
        arr = np.asarray(data, dtype=float)
        if arr.ndim != 2:
            raise ValueError("expected a 2-D array: one row per observation")
        frame = pd.DataFrame(
            arr,
            columns=[f"x{j + 1}" for j in range(arr.shape[1])],
            index=range(1, len(arr) + 1),
        )
    X = frame.to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("data contains missing values; drop or impute them first")
    m_all, p = X.shape
    labels = list(frame.index)
    mask = _baseline_mask(baseline, labels, m_all, minimum=p + 2)
    base = X[mask]
    m = len(base)
    xbar = base.mean(axis=0)
    S = np.cov(base, rowvar=False, ddof=1).reshape(p, p)
    try:
        Sinv = np.linalg.inv(S)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "baseline covariance is singular (collinear or constant columns); "
            "drop redundant variables or use the PCA detector in qualml.ml"
        ) from exc
    D = X - xbar
    W = D @ Sinv
    contrib = D * W
    t2 = contrib.sum(axis=1)
    ucl1 = (m - 1) ** 2 / m * stats.beta.ppf(1 - alpha, p / 2, (m - p - 1) / 2)
    ucl2 = p * (m + 1) * (m - 1) / (m * (m - p)) * stats.f.ppf(1 - alpha, p, m - p)
    ucl = np.where(mask, ucl1, ucl2)
    lim = ChartLimits("t2", np.zeros(m_all), np.zeros(m_all), ucl)
    panel = _panel("t2", labels, np.full(m_all, p), t2, lim, mask, ("N1",))
    contributions = pd.DataFrame(contrib, index=labels, columns=list(frame.columns))
    return _assemble(
        "hotelling_t2",
        [(panel, f"baseline mean/cov, alpha={alpha}", ("N1",))],
        m,
        None,
        extras={
            "contributions": contributions,
            "mean": pd.Series(xbar, index=frame.columns),
            "cov": pd.DataFrame(S, index=frame.columns, columns=frame.columns),
            "ucl_phase1": float(ucl1),
            "ucl_phase2": float(ucl2),
        },
    )
