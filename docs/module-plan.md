# Module plan

The layout follows the Dec 23, 2026 project plan ("ML for quality engineers"): this library's
first release is also the flagship case study (SPC versus ML on the UCI hydraulic test rig),
targeted for April 30, 2027.

Every module returns tidy pandas output with the same core columns where it makes sense
(`chart`/`detector`, `subgroup`, `value`/`score`, `cl`, `lcl`, `ucl`/`threshold`, `phase`,
flags), so an SPC chart and an ML detector can be scored by the same harness.

```
src/cqe_ml/
  spc/            Shewhart charts and run rules                       v0.1  done
    constants.py    d2, d3 (stored), c4 (exact), derived A2..D4
    rules.py        Nelson N1-N8, Western Electric WE1-WE4
    charts.py       xbar_r, xbar_s, imr, p, np, c, u + *_limits helpers
    result.py       ControlChartResult (points, limits, violations, plot)
  monitoring/     EWMA, tabular CUSUM, Hotelling T² (Phase I/II),     v0.2
                  MEWMA, charts on ARIMA/ETS residuals
  capability/     Cp, Cpk, Pp, Ppk, Cpm with confidence bounds;       v0.2
                  takes sigma_hat from spc results; Box-Cox and
                  percentile methods for non-normal data
  evaluation/     ARL by simulation, detection delay vs known fault   v0.3
                  onset, false-alarm rate, recall at a fixed
                  false-alarm budget
  ml/             Isolation Forest, PCA reconstruction error, small   v0.3
                  autoencoder; thresholds from a Phase I false-alarm
                  budget; per-alarm explanations (contributions, SHAP)
  datasets/       Loaders + data cards: UCI hydraulic rig (headline), v0.3
                  Tennessee Eastman (test harness), SECOM
  reliability/    Weibull (MLE, median-rank regression), Kaplan-Meier, stretch, after
                  MTBF, B10 life                                      Apr 30
tests/            mirrors src/; every module ships with textbook-value tests
docs/             this plan, design decisions; later a docs site (mkdocs)
examples/         runnable scripts; the case study notebook lands here
```

## Order of work and why

1. **spc** (done): everything else leans on its constants, sigma estimates and result schema.
2. **monitoring + capability**: EWMA/CUSUM/T² are the fair classical baselines for an ML
   comparison; a Shewhart chart alone is too easy to beat on small shifts.
3. **evaluation**: the scoring harness has to exist before any ML detector, so the ML side
   is judged by ARL and detection delay from day one instead of by accuracy.
4. **ml + datasets**: the case study itself.
5. **reliability**: the plan's stretch goal, on Backblaze data, after the first release.

## Next steps inside spc

- Variable subgroup size for X-bar/R (currently refused, with a pointer to X-bar/S).
- Moving-range span other than 2, and median-of-MR sigma for I-MR (robust to outliers).
- Laney p′ and u′ charts for overdispersed attribute data (large-n attribute data, common
  in utility and telecom systems, often shows overdispersion that makes p-chart limits too tight).
- A short-run / Z-MR chart.
- Iterative Phase I: drop assignable-cause subgroups and recompute limits, with an audit
  trail of what was removed and why.
