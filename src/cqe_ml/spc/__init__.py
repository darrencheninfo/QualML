"""Statistical process control: Shewhart charts and run rules.

>>> from cqe_ml import spc
>>> res = spc.xbar_r(df, value="diameter", subgroup="sample")
>>> res.limits, res.violations, res.in_control
"""

from .charts import (
    c_chart,
    c_limits,
    imr,
    imr_limits,
    np_chart,
    np_limits,
    p_chart,
    p_limits,
    u_chart,
    u_limits,
    xbar_r,
    xbar_r_limits,
    xbar_s,
    xbar_s_limits,
)
from .constants import c4, chart_constants, constants_table, d2, d3
from .result import ChartLimits, ControlChartResult
from .rules import RULES, RULESETS, check_rules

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
    "check_rules",
    "RULES",
    "RULESETS",
    "chart_constants",
    "constants_table",
    "c4",
    "d2",
    "d3",
    "ChartLimits",
    "ControlChartResult",
]
