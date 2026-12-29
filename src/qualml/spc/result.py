"""Result container shared by every control chart."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .rules import RULES

__all__ = ["ChartLimits", "ControlChartResult"]


@dataclass(frozen=True)
class ChartLimits:
    """Center line and control limits for one chart panel.

    Fields are floats, or arrays with one value per subgroup when limits vary
    with subgroup size (p, u, and X-bar/S with unequal n).
    """

    chart: str
    cl: Any
    lcl: Any
    ucl: Any

    def as_dict(self) -> dict[str, Any]:
        return {"chart": self.chart, "cl": self.cl, "lcl": self.lcl, "ucl": self.ucl}


@dataclass(frozen=True)
class ControlChartResult:
    """Output of a control chart function.

    Attributes
    ----------
    kind : chart family, e.g. ``"xbar_r"`` or ``"p"``.
    points : tidy DataFrame, one row per plotted point and panel, with columns
        ``chart, subgroup, n, value, cl, lcl, ucl, phase, beyond_limits,
        violations`` (``violations`` is a comma-separated list of rule ids).
    limits : one row per panel: center line, limits (NaN when they vary by
        point), whether they vary, the estimate used, and baseline size.
    rules : rule ids applied to each panel.
    sigma_hat : estimate of the within-subgroup process sigma, when the chart
        produces one (R-bar/d2, s-bar/c4, MR-bar/d2, or the sigma you supplied).
    extras : chart-specific outputs, e.g. ``"contributions"`` for Hotelling T².
    """

    kind: str
    points: pd.DataFrame
    limits: pd.DataFrame
    rules: dict[str, tuple[str, ...]] = field(default_factory=dict)
    sigma_hat: float | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    # -- convenience -----------------------------------------------------------
    @property
    def charts(self) -> list[str]:
        return list(self.limits.index)

    def chart(self, name: str) -> pd.DataFrame:
        """Rows of ``points`` for one panel, e.g. ``res.chart("xbar")``."""
        if name not in self.charts:
            raise KeyError(f"no panel {name!r}; panels are {self.charts}")
        return self.points[self.points["chart"] == name].reset_index(drop=True)

    @property
    def violations(self) -> pd.DataFrame:
        """Long table: one row per (panel, subgroup, rule) violation."""
        rows = []
        for _, r in self.points[self.points["violations"] != ""].iterrows():
            for rule in r["violations"].split(","):
                rows.append(
                    {
                        "chart": r["chart"],
                        "subgroup": r["subgroup"],
                        "value": r["value"],
                        "rule": rule,
                        "description": RULES[rule],
                    }
                )
        return pd.DataFrame(rows, columns=["chart", "subgroup", "value", "rule", "description"])

    @property
    def in_control(self) -> bool:
        """True when no applied rule flags any point."""
        return bool((self.points["violations"] == "").all())

    def summary(self) -> str:
        lines = [f"{self.kind} control chart, {self.points['subgroup'].nunique()} subgroups"]
        if self.sigma_hat is not None:
            lines.append(f"  sigma_hat = {self.sigma_hat:.6g}")
        for name, row in self.limits.iterrows():
            if row["limits_vary"]:
                lim = "limits vary by subgroup size"
            else:
                lim = f"LCL={row['lcl']:.6g}  CL={row['cl']:.6g}  UCL={row['ucl']:.6g}"
            sub = self.chart(name)
            nflag = int((sub["violations"] != "").sum())
            lines.append(f"  {name:>5}: {lim}  ({nflag} flagged)")
        v = self.violations
        if len(v):
            lines.append("  violations:")
            for _, r in v.iterrows():
                lines.append(
                    f"    {r['chart']} subgroup {r['subgroup']}: {r['rule']} {r['description']}"
                )
        else:
            lines.append("  no rule violations")
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<ControlChartResult {self.kind}: {self.charts}, in_control={self.in_control}>"

    # -- plotting (optional dependency) ---------------------------------------
    def plot(self, figsize: tuple[float, float] | None = None):
        """Plot every panel with matplotlib. Requires the ``plot`` extra."""
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError("plotting needs matplotlib: pip install 'qualml[plot]'") from exc

        names = self.charts
        fig, axes = plt.subplots(
            len(names), 1, sharex=True, squeeze=False, figsize=figsize or (9, 3 * len(names))
        )
        for ax, name in zip(axes[:, 0], names, strict=True):
            d = self.chart(name)
            x = np.arange(len(d))
            ax.plot(x, d["value"], marker="o", ms=4, lw=1, color="0.25")
            for col, style in (("cl", "-"), ("ucl", "--"), ("lcl", "--")):
                ax.step(x, d[col], where="mid", ls=style, lw=1, color="tab:blue")
            bad = d["violations"] != ""
            ax.scatter(
                x[bad], d.loc[bad, "value"], color="tab:red", zorder=3, s=36, label="rule violation"
            )
            ax.set_ylabel(name)
            k = int((d["phase"] == "I").sum())
            if 0 < k < len(d) and (d["phase"].iloc[:k] == "I").all():
                ax.axvline(k - 0.5, color="0.6", lw=1, ls=":")  # Phase I | Phase II
        axes[-1, 0].set_xticks(np.arange(len(d)))
        axes[-1, 0].set_xticklabels([str(s) for s in d["subgroup"]], rotation=90, fontsize=7)
        fig.suptitle(f"{self.kind} control chart")
        fig.tight_layout()
        return fig
