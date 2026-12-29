# cqe-ml

Quality engineering and machine learning, side by side.

`cqe-ml` puts the tools a Certified Quality Engineer already trusts (control charts,
capability, reliability) next to modern anomaly detection and forecasting, and scores
both with the same evidence: false-alarm rate, average run length, detection delay and
an explanation an engineer can defend in an audit or a CAPA.

> Status: pre-alpha (0.1.0.dev0). The `spc` module is implemented and tested. Everything
> else is planned; see [docs/module-plan.md](docs/module-plan.md).

## Scope

In scope:

- Shewhart charts for variables (X-bar/R, X-bar/S, I-MR) and attributes (p, np, c, u),
  with Western Electric and Nelson run rules and Phase I / Phase II limits.
- Small-shift and multivariate monitoring (EWMA, CUSUM, Hotelling T²) and charts on
  time-series residuals for autocorrelated data.
- Process capability (Cp, Cpk, Pp, Ppk, Cpm) with confidence bounds.
- Reliability (Weibull, Kaplan-Meier, MTBF).
- An ML bridge: anomaly detectors whose output uses the same tidy schema as the charts,
  with thresholds set from a Phase I false-alarm budget.
- A scoring harness that compares SPC and ML detectors on the same data.

Out of scope: a GUI, gauge R&R and DOE (possible later), and anything that needs a
proprietary dataset. Results are returned as pandas DataFrames; plotting is optional.

## Install

```bash
pip install -e ".[dev]"        # from a clone; adds pytest, ruff, matplotlib
pip install -e ".[plot]"       # just the optional plotting dependency
```

Core dependencies are `numpy` and `pandas` only.

## Quick start

```python
import pandas as pd
from cqe_ml import spc

# long format: one row per measurement
res = spc.xbar_r(df, value="diameter", subgroup="sample", rules="nelson")

res.limits        # one row per panel: CL, LCL, UCL, method, baseline size
res.points        # tidy: chart, subgroup, n, value, cl, lcl, ucl, phase, beyond_limits, violations
res.violations    # long: chart, subgroup, value, rule, description
res.in_control    # bool
res.sigma_hat     # R-bar/d2, ready for capability work
print(res.summary())
res.plot()        # needs matplotlib

# Phase I limits from the first 20 subgroups, applied to all of them
res = spc.xbar_s(df, value="diameter", subgroup="sample", baseline=20)

# Attribute charts
spc.p_chart(defectives, sample_size)       # sample sizes may vary
spc.u_chart(defects, units)
spc.c_chart(defects, c0=16)                # standard given

# Check a textbook example from its summary statistics
spc.xbar_r_limits(xbarbar=74.001, rbar=0.023, n=5)
```

A runnable example is in [examples/spc_quickstart.py](examples/spc_quickstart.py).

## Conventions

- **Constants.** Only d2 and d3 are stored (computed by numerical integration and checked
  against the published tables); A2, A3, B3-B6, D1-D4 are derived from them and from an
  exact c4. Results can differ from hand calculations that use 3-decimal table values in
  the 3rd or 4th decimal place.
- **Run rules.** A rule flags the point that completes the pattern (the Minitab
  convention). Dispersion charts (R, S, MR) get only the beyond-limits rule unless you pass
  `rules_on_dispersion=True`.
- **Attribute LCLs** are clipped at 0 (and p-chart UCLs at 1).

## Tests

```bash
pytest
```

Tests check the constants against published tables and the limits against worked
examples from the NIST/SEMATECH e-Handbook of Statistical Methods and Montgomery's
*Introduction to Statistical Quality Control*.

## License

MIT (see [LICENSE](LICENSE)).
