"""Isolation Forest, PCA (SPE / T²) and autoencoder detectors."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["DetectionResult", "PCADetector", "IsolationForestDetector", "AutoencoderDetector"]


def _sklearn():
    try:
        import sklearn  # noqa: F401
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("qualml.ml needs scikit-learn: pip install 'qualml[ml]'") from exc


def _as_frame(X: Any) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        df = X.select_dtypes("number")
    else:
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2:
            raise ValueError("expected 2-D data: one row per observation")
        df = pd.DataFrame(arr, columns=[f"x{j + 1}" for j in range(arr.shape[1])])
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("data contains missing values; impute or drop them first")
    return df


@dataclass(frozen=True)
class DetectionResult:
    """Scores, threshold, flags and per-variable contributions for one data set."""

    detector: str
    points: pd.DataFrame
    contributions: pd.DataFrame
    threshold: float

    @property
    def flags(self) -> np.ndarray:
        return self.points["flagged"].to_numpy()

    @property
    def alarms(self) -> pd.DataFrame:
        return self.points[self.points["flagged"]]


class _BaseDetector:
    name = "detector"

    def __init__(
        self,
        false_alarm_rate: float = 0.0027,
        calibration_fraction: float = 0.3,
        random_state: int | None = 0,
    ):
        if not 0 < false_alarm_rate < 1:
            raise ValueError("false_alarm_rate must be in (0, 1)")
        if not 0 < calibration_fraction < 1:
            raise ValueError("calibration_fraction must be in (0, 1)")
        self.false_alarm_rate = false_alarm_rate
        self.calibration_fraction = calibration_fraction
        self.random_state = random_state
        self.threshold_: float | None = None
        self.columns_: list[str] | None = None

    # -- subclass hooks -------------------------------------------------------
    def _fit_model(self, Z: np.ndarray) -> None:
        raise NotImplementedError

    def _contrib(self, Z: np.ndarray) -> np.ndarray:
        """Per-variable terms; their row sum is the score."""
        raise NotImplementedError

    # -- public API -----------------------------------------------------------
    def fit(self, X: Any) -> _BaseDetector:
        """Fit on in-control data in time order. The last ``calibration_fraction``
        of rows sets the threshold; the rest trains the model."""
        _sklearn()
        df = _as_frame(X)
        n = len(df)
        n_cal = int(round(n * self.calibration_fraction))
        n_fit = n - n_cal
        if n_fit < 10 or n_cal < 10:
            raise ValueError(
                f"need more Phase I rows: {n} split into {n_fit} fit / {n_cal} calibration"
            )
        self.columns_ = list(df.columns)
        A = df.to_numpy(dtype=float)
        self.mean_ = A[:n_fit].mean(axis=0)
        sd = A[:n_fit].std(axis=0, ddof=1)
        self.scale_ = np.where(sd > 0, sd, 1.0)
        Z = (A - self.mean_) / self.scale_
        self._fit_model(Z[:n_fit])
        cal_scores = self._contrib(Z[n_fit:]).sum(axis=1)
        if n_cal * self.false_alarm_rate < 1:
            warnings.warn(
                f"{n_cal} calibration rows cannot resolve a false-alarm rate of "
                f"{self.false_alarm_rate}; the threshold is the largest calibration score. "
                "Use more Phase I data or qualml.evaluation.calibrate_arl.",
                stacklevel=2,
            )
        self.threshold_ = float(np.quantile(cal_scores, 1 - self.false_alarm_rate, method="higher"))
        return self

    def _check(self) -> None:
        if self.threshold_ is None:
            raise RuntimeError("call fit() first")

    def _z(self, X: Any) -> tuple[pd.DataFrame, np.ndarray]:
        self._check()
        df = _as_frame(X)
        if list(df.columns) != self.columns_:
            df = df[self.columns_]
        return df, (df.to_numpy(dtype=float) - self.mean_) / self.scale_

    def score(self, X: Any) -> np.ndarray:
        _, Z = self._z(X)
        return self._contrib(Z).sum(axis=1)

    def flags(self, X: Any) -> np.ndarray:
        return self.score(X) > self.threshold_

    def detect(self, X: Any) -> DetectionResult:
        df, Z = self._z(X)
        C = self._contrib(Z)
        s = C.sum(axis=1)
        top = np.array(self.columns_)[np.argmax(C, axis=1)]
        points = pd.DataFrame(
            {
                "detector": self.name,
                "subgroup": list(df.index),
                "value": s,
                "ucl": self.threshold_,
                "flagged": s > self.threshold_,
                "top_variable": top,
            }
        )
        contrib = pd.DataFrame(C, index=df.index, columns=self.columns_)
        return DetectionResult(self.name, points, contrib, float(self.threshold_))

    def as_detector(self):
        """A ``detector(phase1, stream)`` callable for :mod:`qualml.evaluation`."""

        def run(phase1, stream):
            return self.__class__(**self.get_params()).fit(phase1).flags(stream)

        return run

    def get_params(self) -> dict[str, Any]:
        return {
            "false_alarm_rate": self.false_alarm_rate,
            "calibration_fraction": self.calibration_fraction,
            "random_state": self.random_state,
        }


class PCADetector(_BaseDetector):
    """PCA monitoring on standardized data.

    ``statistic="spe"`` (default): squared prediction error (Q), the distance from
    the PCA model plane; catches broken correlations between variables.
    ``statistic="t2"``: Hotelling T² on the retained scores; catches large moves
    within the normal correlation pattern. Contributions for SPE are squared
    residuals; for T² they are d_j * (P L^-1 P' d)_j, which sum to the score.
    """

    name = "pca"

    def __init__(self, n_components: float | int = 0.9, statistic: str = "spe", **kw):
        super().__init__(**kw)
        if statistic not in ("spe", "t2"):
            raise ValueError("statistic must be 'spe' or 't2'")
        self.n_components = n_components
        self.statistic = statistic
        self.name = f"pca_{statistic}"

    def get_params(self):
        return {
            **super().get_params(),
            "n_components": self.n_components,
            "statistic": self.statistic,
        }

    def _fit_model(self, Z):
        from sklearn.decomposition import PCA

        self.model_ = PCA(n_components=self.n_components, svd_solver="full").fit(Z)
        P = self.model_.components_.T
        self._T2_matrix = P @ np.diag(1.0 / self.model_.explained_variance_) @ P.T

    def _contrib(self, Z):
        if self.statistic == "spe":
            recon = self.model_.inverse_transform(self.model_.transform(Z))
            return (Z - recon) ** 2
        return Z * (Z @ self._T2_matrix)


class IsolationForestDetector(_BaseDetector):
    """Isolation Forest anomaly score (higher = more anomalous).

    Isolation Forest has no exact per-variable decomposition, so contributions are
    the score split in proportion to each variable's squared z-score: a rough guide
    to where to look, not an attribution. Use SHAP for a proper one.
    """

    name = "isolation_forest"

    def __init__(self, n_estimators: int = 200, **kw):
        super().__init__(**kw)
        self.n_estimators = n_estimators

    def get_params(self):
        return {**super().get_params(), "n_estimators": self.n_estimators}

    def _fit_model(self, Z):
        from sklearn.ensemble import IsolationForest

        self.model_ = IsolationForest(
            n_estimators=self.n_estimators, random_state=self.random_state
        ).fit(Z)

    def _contrib(self, Z):
        # shift so the score is positive; ordering (and so the threshold) is unchanged
        s = 1.0 - self.model_.score_samples(Z)
        w = Z**2
        tot = w.sum(axis=1, keepdims=True)
        w = np.where(tot > 0, w / np.where(tot > 0, tot, 1.0), 1.0 / Z.shape[1])
        return w * s[:, None]


class AutoencoderDetector(_BaseDetector):
    """Small dense autoencoder (scikit-learn MLP), scored by reconstruction error.

    Default architecture p -> 2b -> b -> 2b -> p with bottleneck b = max(1, p // 3).
    Contributions are per-variable squared reconstruction errors (mean over
    variables = score). No PyTorch needed; for large data sets swap in a deep
    learning framework behind the same interface.
    """

    name = "autoencoder"

    def __init__(
        self,
        bottleneck: int | None = None,
        max_iter: int = 2000,
        alpha: float = 1e-4,
        **kw,
    ):
        super().__init__(**kw)
        self.bottleneck = bottleneck
        self.max_iter = max_iter
        self.alpha = alpha

    def get_params(self):
        return {
            **super().get_params(),
            "bottleneck": self.bottleneck,
            "max_iter": self.max_iter,
            "alpha": self.alpha,
        }

    def _fit_model(self, Z):
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.neural_network import MLPRegressor

        p = Z.shape[1]
        b = self.bottleneck or max(1, p // 3)
        self.model_ = MLPRegressor(
            hidden_layer_sizes=(2 * b, b, 2 * b),
            activation="tanh",
            alpha=self.alpha,
            max_iter=self.max_iter,
            early_stopping=False,
            random_state=self.random_state,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.model_.fit(Z, Z)

    def _contrib(self, Z):
        recon = self.model_.predict(Z)
        if recon.ndim == 1:
            recon = recon[:, None]
        return (Z - recon) ** 2 / Z.shape[1]
