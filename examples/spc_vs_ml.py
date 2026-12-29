"""SPC versus ML on synthetic data with known fault starts.

Run from the repository root:  python examples/spc_vs_ml.py   (needs qualml[all])

Two fault types on 5 correlated sensors (pairwise correlation 0.7):
  A. a 1-sigma mean shift in x1          (what control charts are built for)
  B. a correlation break: x1 moves against the other sensors by 2 sigma
Every detector is set for the same in-control false-alarm budget, ARL0 about 370:
  - Shewhart I chart: 3-sigma limits (per-point rate 0.0027)
  - EWMA and CUSUM: L and h calibrated by simulation to ARL0 = 370
  - Hotelling T2: alpha = 0.0027
  - ML detectors: threshold at the 1 - 0.0027 quantile of held-out Phase I scores
Results are means over 20 runs; delay is in points after the fault starts.
"""

import warnings

from qualml import monitoring as mon
from qualml.datasets import make_runs, make_shift_stream
from qualml.evaluation import calibrate_arl, evaluate, summarize
from qualml.evaluation.adapters import chart_detector, model_detector
from qualml.ml import AutoencoderDetector, IsolationForestDetector, PCADetector
from qualml.spc import imr

warnings.filterwarnings("ignore", category=UserWarning)
TARGET_ARL0 = 370
COMMON = dict(n_phase1=2000, n_stream=400, p=5, corr=0.7, fault_start=100)

# --- 1. calibrate EWMA L and CUSUM h to the same in-control ARL --------------------
ic = make_shift_stream(
    fault_start=None, seed=99, **{k: v for k, v in COMMON.items() if k != "fault_start"}
)


def ic_stream(rng):
    return make_shift_stream(
        rng=rng, n_phase1=1, n_stream=3000, p=5, corr=0.7, fault_start=None
    ).stream


ewma_cal = calibrate_arl(
    lambda L: chart_detector(mon.ewma, column="x1", lam=0.2, L=L),
    (2.0, 3.5),
    TARGET_ARL0,
    ic.phase1,
    ic_stream,
    n_runs=150,
)
cusum_cal = calibrate_arl(
    lambda h: chart_detector(mon.cusum, column="x1", k=0.5, h=h),
    (3.0, 7.0),
    TARGET_ARL0,
    ic.phase1,
    ic_stream,
    n_runs=150,
)
print(f"EWMA  lam=0.2: L = {ewma_cal['param']:.3f}  (simulated ARL0 {ewma_cal['arl']:.0f})")
print(f"CUSUM k=0.5:   h = {cusum_cal['param']:.3f}  (simulated ARL0 {cusum_cal['arl']:.0f})")

a = 1 / TARGET_ARL0
detectors = {
    "Shewhart I (x1)": chart_detector(imr, column="x1", rules="limits", panels=["i"]),
    "EWMA (x1)": chart_detector(mon.ewma, column="x1", lam=0.2, L=ewma_cal["param"]),
    "CUSUM (x1)": chart_detector(mon.cusum, column="x1", k=0.5, h=cusum_cal["param"]),
    "Hotelling T2": chart_detector(mon.hotelling_t2, alpha=a),
    "PCA SPE": model_detector(lambda: PCADetector(n_components=2, false_alarm_rate=a)),
    "PCA T2": model_detector(
        lambda: PCADetector(n_components=2, statistic="t2", false_alarm_rate=a)
    ),
    "Isolation Forest": model_detector(lambda: IsolationForestDetector(false_alarm_rate=a)),
    "Autoencoder": model_detector(lambda: AutoencoderDetector(max_iter=500, false_alarm_rate=a)),
}

scenarios = {
    "A. 1-sigma mean shift in x1": dict(shift=1.0),
    "B. correlation break in x1": dict(shift=2.0, break_correlation=True),
}
for title, kw in scenarios.items():
    runs = make_runs(20, seed=7, **COMMON, **kw)
    table = summarize(evaluate(detectors, runs))
    cols = ["detection_rate", "mean_delay", "median_delay", "false_alarm_rate"]
    print(f"\n{title}")
    print(table[cols].round(3).to_string())
