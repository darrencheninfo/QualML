"""ML anomaly detectors that speak control-chart language.

Each detector is fit on in-control Phase I data only. Its alarm threshold is set
from a false-alarm budget (default 0.0027 per point, the same rate as a 3-sigma
Shewhart chart, ARL0 about 370 for independent points) on a held-out, later slice
of Phase I, so the threshold is not tuned on the rows the model learned from.

``detect(X)`` returns a :class:`DetectionResult` whose ``points`` table mirrors
``ControlChartResult.points`` (value = anomaly score, ucl = threshold) and whose
``contributions`` say which variables drove each score.

Needs scikit-learn (``pip install 'qualml[ml]'``).
"""

from .detectors import (
    AutoencoderDetector,
    DetectionResult,
    IsolationForestDetector,
    PCADetector,
)

__all__ = ["AutoencoderDetector", "DetectionResult", "IsolationForestDetector", "PCADetector"]
