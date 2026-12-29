"""Small-shift and multivariate monitoring: EWMA, tabular CUSUM and Hotelling T².

These are the classical baselines an ML detector has to beat. A Shewhart chart
alone is slow on shifts under about 1.5 sigma, so beating it proves little.

All three return a :class:`qualml.spc.ControlChartResult` with the same tidy
``points`` schema as the Shewhart charts, and accept ``baseline=`` for Phase I.
"""

from .charts import cusum, ewma, hotelling_t2

__all__ = ["cusum", "ewma", "hotelling_t2"]
