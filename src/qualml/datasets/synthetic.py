"""Synthetic multivariate process data with a known fault start."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..evaluation.harness import Run

__all__ = ["make_hydraulic_standin", "make_runs", "make_shift_stream"]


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


def make_hydraulic_standin(
    n_cycles: int = 2205, seed: int | None = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A synthetic stand-in shaped like :func:`load_hydraulic` output, for smoke tests.

    Not the real rig: correlated per-cycle features for the 17 sensors (mean and
    std), with condition labels that change in blocks and invented fault effects
    (cooler -> temperatures, valve -> pressures, pump leakage -> flows,
    accumulator -> pressure spread). Use it to check that code runs end to end,
    never to report results.
    """
    from .hydraulic import HYDRAULIC_SENSORS

    rng = np.random.default_rng(seed)
    idx = pd.RangeIndex(1, n_cycles + 1, name="cycle")
    block = np.arange(n_cycles) // 15

    def pick(levels, weights):
        draw = rng.choice(levels, size=block.max() + 1, p=weights)
        return draw[block]

    cond = pd.DataFrame(
        {
            "cooler": pick([100, 20, 3], [0.6, 0.2, 0.2]),
            "valve": pick([100, 90, 80, 73], [0.55, 0.15, 0.15, 0.15]),
            "pump_leakage": pick([0, 1, 2], [0.6, 0.2, 0.2]),
            "accumulator": pick([130, 115, 100, 90], [0.55, 0.15, 0.15, 0.15]),
        },
        index=idx,
    )
    cond["stable"] = (rng.random(n_cycles) < 0.05).astype(int)

    sensors = list(HYDRAULIC_SENSORS)
    p = len(sensors)
    latent = rng.standard_normal((n_cycles, 3))
    load = rng.normal(0, 0.6, size=(3, p))
    base = latent @ load + rng.standard_normal((n_cycles, p)) * 0.5
    eff = np.zeros((n_cycles, p))
    col = {s: j for j, s in enumerate(sensors)}
    cool = (100 - cond["cooler"].to_numpy()) / 97
    for s in ("TS1", "TS2", "TS3", "TS4"):
        eff[:, col[s]] += 2.0 * cool
    valve = (100 - cond["valve"].to_numpy()) / 27
    for s in ("PS1", "PS2", "PS3"):
        eff[:, col[s]] -= 1.5 * valve
    leak = cond["pump_leakage"].to_numpy() / 2
    for s in ("FS1", "FS2"):
        eff[:, col[s]] -= 1.2 * leak
    acc = (130 - cond["accumulator"].to_numpy()) / 40
    means = base + eff
    spread = np.abs(rng.normal(1.0, 0.1, size=(n_cycles, p)))
    spread[:, col["PS1"]] += 0.8 * acc
    spread[:, col["PS4"]] += 0.8 * acc
    feats = {}
    for j, s in enumerate(sensors):
        feats[f"{s}_mean"] = 100 + 5 * means[:, j]
        feats[f"{s}_std"] = spread[:, j]
    return pd.DataFrame(feats, index=idx), cond
