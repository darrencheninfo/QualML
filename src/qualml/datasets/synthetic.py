"""Synthetic multivariate process data with a known fault start."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..evaluation.harness import Run

__all__ = ["make_shift_stream", "make_runs"]


def _cov(p: int, corr: float) -> np.ndarray:
    if not -1 / (p - 1 if p > 1 else 1) < corr < 1:
        raise ValueError("corr must keep the covariance positive definite")
    C = np.full((p, p), corr)
    np.fill_diagonal(C, 1.0)
    return C


def _ar_noise(rng, n, cov, phi):
    L = np.linalg.cholesky(cov)
    e = rng.standard_normal((n, cov.shape[0])) @ L.T
    if phi == 0:
        return e
    out = np.empty_like(e)
    scale = np.sqrt(1 - phi**2)  # keep the marginal variance at 1
    prev = e[0]
    out[0] = prev
    for t in range(1, n):
        prev = phi * prev + scale * e[t]
        out[t] = prev
    return out


def make_shift_stream(
    n_phase1: int = 500,
    n_stream: int = 300,
    p: int = 5,
    fault_start: int | None = 100,
    shift: float | Sequence[float] = 1.0,
    shift_columns: Sequence[int] | None = (0,),
    corr: float = 0.5,
    break_correlation: bool = False,
    phi: float = 0.0,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> Run:
    """One run: in-control Phase I, then a stream whose mean shifts at ``fault_start``.

    Variables are standard normal with equal pairwise correlation ``corr`` and
    optional AR(1) autocorrelation ``phi`` (to show what autocorrelation does to
    charts that assume independence). ``shift`` is in sigma units, applied to
    ``shift_columns``. ``break_correlation=True`` instead makes the first shifted
    column move against the others (a fault a univariate chart cannot see but
    T² or PCA-SPE can), with ``shift`` as its size.
    """
    rng = rng or np.random.default_rng(seed)
    cov = _cov(p, corr)
    cols = [f"x{j + 1}" for j in range(p)]
    total = n_phase1 + n_stream
    noise = _ar_noise(rng, total, cov, phi)
    phase1 = pd.DataFrame(noise[:n_phase1], columns=cols)
    stream = noise[n_phase1:].copy()
    if fault_start is not None:
        if not 0 <= fault_start < n_stream:
            raise ValueError("fault_start must lie inside the stream")
        idx = list(shift_columns) if shift_columns is not None else list(range(p))
        if break_correlation:
            j = idx[0]
            others = [k for k in range(p) if k != j]
            # move x_j opposite to the mean of the other variables
            stream[fault_start:, j] -= float(np.atleast_1d(shift)[0]) * np.sign(
                stream[fault_start:, others].mean(axis=1)
            )
        else:
            delta = np.zeros(p)
            delta[idx] = shift
            stream[fault_start:] += delta
    meta = {
        "shift": shift,
        "shift_columns": shift_columns,
        "corr": corr,
        "phi": phi,
        "break_correlation": break_correlation,
    }
    return Run(phase1, pd.DataFrame(stream, columns=cols), fault_start, "synthetic", meta)


def make_runs(n_runs: int = 20, seed: int = 0, **kwargs) -> list[Run]:
    """``n_runs`` independent runs from :func:`make_shift_stream` with labels run_0.."""
    rng = np.random.default_rng(seed)
    runs = []
    for i in range(n_runs):
        r = make_shift_stream(rng=rng, **kwargs)
        runs.append(Run(r.phase1, r.stream, r.fault_start, f"run_{i}", r.meta))
    return runs
