"""qualml: quality engineering and machine learning, side by side.

Subpackages
-----------
spc          Shewhart control charts and run rules (implemented, v0.1)
capability   Cp/Cpk/Pp/Ppk, non-normal capability (planned)
reliability  Weibull, Kaplan-Meier, MTBF (planned)
monitoring   EWMA, CUSUM, Hotelling T^2, residual charts (planned)
ml           Anomaly detectors wrapped to emit chart-style output (planned)
evaluation   ARL, detection delay, false-alarm rate scoring harness (planned)
datasets     Loaders for openly licensed benchmark data (planned)
"""

__version__ = "0.1.0.dev0"

from . import spc

__all__ = ["spc", "__version__"]
