# Module plan

The layout follows the Dec 23, 2026 project plan ("ML for quality engineers"): this library's
first release is also the flagship case study (SPC versus ML on the UCI hydraulic test rig),
targeted for April 30, 2027.

Every module returns tidy pandas output with the same core columns where it makes sense
(`chart`/`detector`, `subgroup`, `value`/`score`, `cl`, `lcl`, `ucl`/`threshold`, `phase`,
flags), so an SPC chart and an ML detector can be scored by the same harness.

```
src/qualml/
  spc/            Shewhart charts and run rules                       v0.1  done
    constants.py    d2, d3 (stored), c4 (exact), derived A2..D4
    rules.py        Nelson N1-N8, Western Electric WE1-WE4
    charts.py       xbar_r, xbar_s, imr, p, np, c, u + *_limits helpers
    result.py       ControlChartResult (points, limits, violations, plot)
  monitoring/     EWMA, tabular CUSUM, Hotelling T² (Phase I/II)      v0.1  done
                  next: MEWMA, charts on ARIMA/ETS residuals
  capability/     Cp, Cpk, Pp, Ppk, Cpm with confidence bounds;       v0.2
                  takes sigma_hat from spc results; Box-Cox and
                  percentile methods for non-normal data
  evaluation/     ARL by simulation, ARL calibration, detection       v0.1  done
                  delay vs known fault onset, false-alarm rate;
                  adapters wrap any chart or model as a detector
  ml/             Isolation Forest, PCA (SPE and T²), small           v0.1  done
                  autoencoder; thresholds from a held-out Phase I
                  false-alarm budget; per-variable contributions
                  next: SHAP explanations, windowed features
  datasets/       Synthetic shift/correlation-break generator;        v0.1  done
                  UCI hydraulic rig loader (not yet run on the real
                  download); next: data cards, Tennessee Eastman
                  once its license is confirmed, SECOM
  reliability/    Weibull (MLE, median-rank regression), Kaplan-Meier, stretch, after
                  MTBF, B10 life                                      Apr 30
tests/            mirrors src/; every module ships with textbook-value tests
docs/             this plan, design decisions; later a docs site (mkdocs)
examples/         runnable scripts; the case study notebook lands here
```

## Order of work and why

1. **spc, monitoring, evaluation, ml, datasets** (done, v0.1).
2. **Case study** on the real hydraulic rig data: pipeline built (`qualml.casestudies`,
   `examples/hydraulic_case_study.py`) and tested on a stand-in; next is running it on
   the real download and writing up the findings.
3. **capability**: Cp/Cpk/Pp/Ppk with confidence bounds, reusing `sigma_hat`.
4. **monitoring extras**: MEWMA and residual charts for autocorrelated sensors.
5. **reliability**: the plan's stretch goal, on Backblaze data, after the first release.

## Next steps inside spc

- Variable subgroup size for X-bar/R (currently refused, with a pointer to X-bar/S).
- Moving-range span other than 2, and median-of-MR sigma for I-MR (robust to outliers).
- Laney p′ and u′ charts for overdispersed attribute data (large-n attribute data, common
  in utility and telecom systems, often shows overdispersion that makes p-chart limits too tight).
- A short-run / Z-MR chart.
- Iterative Phase I: drop assignable-cause subgroups and recompute limits, with an audit
  trail of what was removed and why.
