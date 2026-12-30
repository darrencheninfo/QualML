"""Benchmark data: a synthetic generator with known fault starts, and a loader
for the UCI hydraulic test rig (the project's headline case).

Nothing is vendored. ``load_hydraulic`` reads a folder you downloaded and
unzipped yourself (or downloads it to a cache when ``download=True``).
"""

from .hydraulic import HYDRAULIC_SENSORS, hydraulic_cycle_features, load_hydraulic
from .scenarios import (
    HYDRAULIC_OPTIMAL,
    VIRTUAL_SENSORS,
    CycleScenarios,
    component_scenarios,
    hydraulic_scenarios,
)
from .synthetic import make_hydraulic_standin, make_runs, make_shift_stream

__all__ = [
    "HYDRAULIC_OPTIMAL",
    "HYDRAULIC_SENSORS",
    "VIRTUAL_SENSORS",
    "CycleScenarios",
    "component_scenarios",
    "hydraulic_scenarios",
    "hydraulic_cycle_features",
    "load_hydraulic",
    "make_hydraulic_standin",
    "make_runs",
    "make_shift_stream",
]
