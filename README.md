# qualml

Quality engineering and machine learning, side by side.

`qualml` puts the tools a Certified Quality Engineer already trusts (control charts,
capability, reliability) next to modern anomaly detection and forecasting, and scores
both with the same evidence: false-alarm rate, average run length, detection delay and
an explanation an engineer can defend in an audit or a CAPA.

> Status: pre-alpha (0.1.0.dev0). Implemented and tested: `spc`, `monitoring`, `evaluation`,
> `ml` and `datasets`. Planned: `capability` and `reliability`. See
> [docs/module-plan.md](docs/module-plan.md).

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
pip install -e ".[dev]"        # from a clone: everything plus pytest and ruff
pip install -e ".[all]"        # matplotlib, scipy, scikit-learn
```

Core dependencies are `numpy` and `pandas` only. Extras: `plot` (matplotlib), `stats`
(scipy, for Hotelling T² limits) and `ml` (scikit-learn).

## Quick start

```python
import pandas as pd
from qualml import spc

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

### SPC versus ML, on the same evidence

```python
from qualml import monitoring as mon
from qualml.datasets import make_runs
from qualml.evaluation import evaluate, summarize
from qualml.evaluation.adapters import chart_detector, model_detector
from qualml.ml import PCADetector

runs = make_runs(20, n_phase1=2000, n_stream=400, fault_start=100, shift=1.0)
detectors = {
    "EWMA (x1)": chart_detector(mon.ewma, column="x1", lam=0.2, L=2.86),
    "Hotelling T2": chart_detector(mon.hotelling_t2, alpha=1 / 370),
    "PCA SPE": model_detector(lambda: PCADetector(false_alarm_rate=1 / 370)),
}
summarize(evaluate(detectors, runs))   # detection rate, delay, false-alarm rate
```

Tune every detector to the same in-control ARL before comparing delays
(`qualml.evaluation.calibrate_arl`); otherwise the one that alarms most looks fastest.

Runnable examples: [examples/spc_quickstart.py](examples/spc_quickstart.py),
[examples/spc_vs_ml.py](examples/spc_vs_ml.py) and
[examples/hydraulic_case_study.py](examples/hydraulic_case_study.py).

### Data

`qualml.datasets.load_hydraulic(path)` reads the UCI hydraulic test rig data
(Helwig et al., 2015, CC BY 4.0) into per-cycle features and condition labels.
`make_shift_stream` / `make_runs` generate correlated, optionally autocorrelated data with
a known fault start for harness tests.

### Case study: hydraulic test rig

```bash
python examples/hydraulic_case_study.py --download   # ~73 MB the first time
```

The real rig has only about ten cycles with all four components healthy at once, so by
default each component is judged on its own: Phase I is the first 60% of stable cycles
where that component is optimal (the others vary freely), the false-alarm rate is
measured on the remaining such cycles, and detection rates are measured on the cycles
where that component is degraded, for each level of cooler, valve, pump leakage and
accumulator. Six detectors (per-feature Shewhart with a Bonferroni limit, Hotelling
T², PCA SPE and T², Isolation Forest, autoencoder) share one false-alarm budget, and the
report lists which sensor each detector blames for every fault. `--standin` runs the same
pipeline on synthetic data as a smoke test.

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

Tests check the constants against published tables, the limits against worked examples
from the NIST/SEMATECH e-Handbook of Statistical Methods and Montgomery's *Introduction to
Statistical Quality Control*, EWMA/CUSUM/T² against hand calculations and their textbook
formulas, the Shewhart in-control ARL against 370 by simulation, and each ML detector's
in-control false-alarm rate against its budget.

## License

MIT (see [LICENSE](LICENSE)).
