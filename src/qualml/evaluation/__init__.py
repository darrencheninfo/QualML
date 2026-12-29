"""Scoring harness: compare SPC charts and ML detectors on the same evidence.

A *detector* here is any callable ``detector(phase1, stream) -> bool array`` that
learns from in-control Phase I data and returns one alarm flag per row of the
monitored stream. Adapters in :mod:`qualml.evaluation.adapters` turn every chart
in :mod:`qualml.spc` / :mod:`qualml.monitoring` and every model in
:mod:`qualml.ml` into one.

Metrics (per run, then summarized per detector):

* **false alarms**: alarms before the known fault start, and their rate per point
* **detection**: whether any alarm occurs at or after the fault start
* **detection delay**: points from the fault start to the first alarm at or after it
* **ARL**: average run length to the first alarm, by simulation (in-control ARL0,
  out-of-control ARL1), with standard error and censoring count

The fair-comparison rule: tune every detector to the same in-control ARL first
(``calibrate_arl``), then compare delays. A detector that alarms more often will
always look faster.
"""

from .harness import (
    Run,
    calibrate_arl,
    detection_table,
    estimate_arl,
    evaluate,
    first_alarm,
    run_length,
    score_run,
    summarize,
)

__all__ = [
    "Run",
    "calibrate_arl",
    "detection_table",
    "estimate_arl",
    "evaluate",
    "first_alarm",
    "run_length",
    "score_run",
    "summarize",
]
