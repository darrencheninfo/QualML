# Design decisions

Defaults chosen so work could start. Items marked **open** are yours to confirm.

## Open

### License (default: MIT)
- **MIT**: simplest, most familiar to employers, maximizes reuse.
- **Apache-2.0**: same freedoms plus an explicit patent grant; common in ML libraries.
- **GPL/AGPL**: forces derivatives open; discourages corporate use, which works against
  the portfolio goal.

### Dependency footprint (default: numpy + pandas only)
`matplotlib` (plot), `scipy` (stats: T² limits, later reliability) and `scikit-learn` (ml) are optional extras,
so `pip install qualml` stays light for someone who only wants control charts. The cost is
a slightly more complex install story (`pip install "qualml[ml]"`).

### Python versions (default: 3.10+)
Matches what current pandas supports; drops 3.9.

## Settled in v0.1 (change any of these if you disagree)

- **Package name: `qualml`.** Picked Dec 29, 2026 over the working name `cqe-ml`: "CQE" is ASQ's certification name, so a package called `cqe-ml` could read as ASQ-affiliated or endorsed. `qualml` was free on PyPI when checked that day; it is not reserved until the first upload.

- **Unrounded constants.** d2 and d3 are stored to 6 decimals from numerical integration;
  everything else is derived. Hand calculations with table values (1.128, 2.66, 0.577)
  differ in the 3rd to 4th decimal. The NIST I-MR test shows the size of the difference
  (UCL 55.8024 here vs 55.8041 printed).
- **Run-rule flagging** marks the point that completes a pattern and every later point
  while it continues (Minitab convention), not every point in the pattern.
- **Run rules on dispersion charts**: beyond-limits only, unless `rules_on_dispersion=True`.
- **Short windows at the start of a series**: "2 of 3" and "4 of 5" rules can fire before
  three or five points exist (two consecutive points beyond 2 sigma already satisfy 2 of 3).
- **Unequal n on X-bar/S** uses the pooled s and per-subgroup A3/B3/B4 (Montgomery 6.3.2).
  X-bar/R refuses unequal n.
- **"Beyond" means strictly outside.** A point exactly on a limit is not flagged.
- **Attribute limits** are clipped at 0 (and p at 1). Zones on attribute charts are placed
  from the UCL side, so a clipped LCL does not distort the zone tests above the center.
- **Missing values** inside a subgroup are dropped (n shrinks). A missing plotted value
  breaks every run rule. Attribute inputs refuse missing values.
- **Build backend**: hatchling with a `src/` layout.
- **Detector interface**: anything that maps (Phase I data, stream) to one boolean per
  stream row. Charts and models are wrapped by `qualml.evaluation.adapters`.
- **ML thresholds** come from a held-out, later slice of Phase I (default 30%), not from the
  rows the model was trained on, so the false-alarm budget is not optimistic. With fewer
  than 1/rate calibration rows the detector warns, because the quantile cannot resolve it.
- **EWMA and CUSUM sigma** defaults to MR-bar/d2 from the baseline, matching the I-MR chart.
- **No PyTorch**: the autoencoder is a scikit-learn MLP. Swap in a deep-learning backend
  behind the same interface if a data set needs it.
