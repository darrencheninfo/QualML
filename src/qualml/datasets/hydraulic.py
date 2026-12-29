"""Loader for the UCI "Condition monitoring of hydraulic systems" data set.

Helwig, N., Pignanelli, E., & Schütze, A. (2015). Condition monitoring of hydraulic
systems [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CW21
License: CC BY 4.0.

Layout, per the data set's description: one text file per sensor, one row per
60-second load cycle (2,205 cycles), tab-separated samples across the row; and
``profile.txt`` with five condition columns per cycle. The loader checks row and
column counts against that description and raises if they differ.

Status: written to the published file layout and tested on synthetic files in that
layout. It has not yet been run against the real download (the build machine could
not reach the UCI site). Run ``load_hydraulic(path)`` once locally to confirm.
"""

from __future__ import annotations

import io
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "HYDRAULIC_SENSORS",
    "HYDRAULIC_CONDITIONS",
    "load_hydraulic",
    "hydraulic_cycle_features",
]

# sensor: (physical quantity, unit, sampling rate in Hz)
HYDRAULIC_SENSORS: dict[str, tuple[str, str, int]] = {
    "PS1": ("pressure", "bar", 100),
    "PS2": ("pressure", "bar", 100),
    "PS3": ("pressure", "bar", 100),
    "PS4": ("pressure", "bar", 100),
    "PS5": ("pressure", "bar", 100),
    "PS6": ("pressure", "bar", 100),
    "EPS1": ("motor power", "W", 100),
    "FS1": ("volume flow", "l/min", 10),
    "FS2": ("volume flow", "l/min", 10),
    "TS1": ("temperature", "degC", 1),
    "TS2": ("temperature", "degC", 1),
    "TS3": ("temperature", "degC", 1),
    "TS4": ("temperature", "degC", 1),
    "VS1": ("vibration", "mm/s", 1),
    "CE": ("cooling efficiency (virtual)", "%", 1),
    "CP": ("cooling power (virtual)", "kW", 1),
    "SE": ("efficiency factor (virtual)", "%", 1),
}

HYDRAULIC_CONDITIONS = {
    "cooler": "cooler condition, %: 100 full efficiency, 20 reduced, 3 close to total failure",
    "valve": "valve condition, %: 100 optimal, 90 small lag, 80 severe lag, 73 near failure",
    "pump_leakage": "internal pump leakage: 0 none, 1 weak, 2 severe",
    "accumulator": "accumulator pressure, bar: 130 optimal, 115, 100, 90 near failure",
    "stable": "0 = conditions were stable, 1 = static conditions may not have been reached",
}

_CYCLE_SECONDS = 60
_URL = "https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip"


def _default_cache() -> Path:
    return Path(os.environ.get("QUALML_DATA", Path.home() / ".cache" / "qualml")) / "hydraulic"


def _download(dest: Path) -> Path:  # pragma: no cover - network
    dest.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(_URL, timeout=120) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        for member in z.namelist():
            name = Path(member).name
            if name.endswith(".txt") and not member.startswith(("/", "..")):
                (dest / name).write_bytes(z.read(member))
    return dest


def _find_root(path: Path) -> Path:
    if (path / "profile.txt").exists():
        return path
    hits = list(path.rglob("profile.txt"))
    if not hits:
        raise FileNotFoundError(f"no profile.txt under {path}")
    return hits[0].parent


def _read_matrix(file: Path) -> np.ndarray:
    return np.loadtxt(file, delimiter="\t", ndmin=2)


def load_hydraulic(
    path: str | os.PathLike | None = None,
    *,
    download: bool = False,
    sensors: list[str] | None = None,
    stats: tuple[str, ...] = ("mean",),
    raw: bool = False,
):
    """Load the hydraulic rig data as per-cycle features plus condition labels.

    Parameters
    ----------
    path : folder holding the unzipped .txt files (searched recursively). Defaults
        to ``$QUALML_DATA/hydraulic`` or ``~/.cache/qualml/hydraulic``.
    download : fetch the zip from UCI into that folder if it is missing.
    sensors : subset of :data:`HYDRAULIC_SENSORS` (default: all 17).
    stats : per-cycle summaries to compute: any of ``mean, std, min, max, slope``.
    raw : also return the raw sample matrices.

    Returns
    -------
    features : DataFrame, one row per cycle (index ``cycle`` from 1), columns
        like ``PS1_mean``. Row order is the recording order, which is time order.
    conditions : DataFrame with columns cooler, valve, pump_leakage, accumulator, stable.
    raw_data : dict sensor -> (cycles x samples) array, only if ``raw=True``.
    """
    root = Path(path) if path is not None else _default_cache()
    if not (root.exists() and list(root.rglob("profile.txt"))):
        if not download:
            raise FileNotFoundError(
                f"hydraulic data not found under {root}. Download and unzip it from "
                "https://doi.org/10.24432/C5CW21, or call load_hydraulic(download=True)."
            )
        _download(root)  # pragma: no cover - network
    root = _find_root(root)

    prof = _read_matrix(root / "profile.txt")
    if prof.shape[1] != 5:
        raise ValueError(f"profile.txt has {prof.shape[1]} columns; expected 5")
    conditions = pd.DataFrame(
        prof,
        columns=list(HYDRAULIC_CONDITIONS),
        index=pd.RangeIndex(1, len(prof) + 1, name="cycle"),
    ).astype({"pump_leakage": int, "stable": int})

    names = sensors or list(HYDRAULIC_SENSORS)
    unknown = set(names) - set(HYDRAULIC_SENSORS)
    if unknown:
        raise ValueError(f"unknown sensors {sorted(unknown)}")
    mats = {}
    for s in names:
        M = _read_matrix(root / f"{s}.txt")
        expected = HYDRAULIC_SENSORS[s][2] * _CYCLE_SECONDS
        if M.shape != (len(prof), expected):
            raise ValueError(
                f"{s}.txt is {M.shape[0]} x {M.shape[1]}; expected {len(prof)} x {expected}"
            )
        mats[s] = M
    features = hydraulic_cycle_features(mats, stats=stats)
    features.index = conditions.index
    return (features, conditions, mats) if raw else (features, conditions)


def hydraulic_cycle_features(
    mats: dict[str, np.ndarray], stats: tuple[str, ...] = ("mean",)
) -> pd.DataFrame:
    """Summarize each (cycles x samples) sensor matrix into per-cycle features."""
    funcs = {
        "mean": lambda M: M.mean(axis=1),
        "std": lambda M: M.std(axis=1, ddof=1),
        "min": lambda M: M.min(axis=1),
        "max": lambda M: M.max(axis=1),
        "slope": lambda M: np.polyfit(np.arange(M.shape[1]), M.T, 1)[0],
    }
    bad = set(stats) - set(funcs)
    if bad:
        raise ValueError(f"unknown stats {sorted(bad)}; choose from {sorted(funcs)}")
    cols = {}
    for s, M in mats.items():
        for st in stats:
            cols[f"{s}_{st}"] = funcs[st](M)
    return pd.DataFrame(cols)
