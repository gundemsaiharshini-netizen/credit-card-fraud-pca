"""PCA Reconstruction Error detector for credit card fraud anomaly detection."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.preprocessing import RobustScaler, StandardScaler

ScalerType = Literal["robust", "standard"]
ThresholdMetric = Literal["f1", "f2", "youden"]


class PCAReconstructionDetector:
    """Anomaly detector using PCA projection and reconstruction MSE.

    Fits a feature scaler and PCA exclusively on normal transactions (`Class = 0`).
    Transactions with reconstruction error above `threshold_` are flagged as fraud (`1`).
    """

    def __init__(
        self,
        n_components: int | float = 0.95,
        scaler_type: ScalerType = "robust",
        random_state: int = 42,
    ) -> None:
        self.n_components = n_components
        self.scaler_type = scaler_type
        self.random_state = random_state

        self.scaler_ = self._make_scaler(scaler_type)
        self.pca_ = PCA(n_components=n_components, random_state=random_state)
        self.threshold_: float | None = None
        self.is_fitted_: bool = False

    @staticmethod
    def _make_scaler(scaler_type: ScalerType):
        if scaler_type == "robust":
            return RobustScaler()
        if scaler_type == "standard":
            return StandardScaler()
        raise ValueError(f"Unsupported scaler_type '{scaler_type}'. Choose 'robust' or 'standard'.")

    def fit(self, X_normal: np.ndarray) -> "PCAReconstructionDetector":
        """Fit scaler and PCA on normal (non-fraud) transactions."""
        if X_normal.ndim != 2 or X_normal.shape[0] == 0:
            raise ValueError("X_normal must be a non-empty 2D array.")

        X_scaled = self.scaler_.fit_transform(X_normal)
        self.pca_.fit(X_scaled)
        self.is_fitted_ = True

        # Default fallback threshold at 99.5th percentile of training normal errors
        train_errors = self.reconstruction_error(X_normal)
        self.threshold_ = float(np.percentile(train_errors, 99.5))
        return self

    def reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        """Compute per-sample Mean Squared Reconstruction Error."""
        if not self.is_fitted_:
            raise RuntimeError("Detector must be fitted before calling reconstruction_error().")

        X_scaled = self.scaler_.transform(X)
        X_projected = self.pca_.transform(X_scaled)
        X_reconstructed = self.pca_.inverse_transform(X_projected)
        return np.mean((X_scaled - X_reconstructed) ** 2, axis=1)

    def tune_threshold(
        self,
        X_val: np.ndarray,
        y_val: np.ndarray,
        metric: ThresholdMetric = "f1",
    ) -> float:
        """Select optimal decision threshold on validation data."""
        scores = self.reconstruction_error(X_val)

        # Fallback if validation set contains only a single class
        if len(np.unique(y_val)) < 2:
            self.threshold_ = float(np.percentile(scores, 99.5))
            return self.threshold_

        if metric in ("f1", "f2"):
            beta = 1.0 if metric == "f1" else 2.0
            precision, recall, thresholds = precision_recall_curve(y_val, scores)
            if len(thresholds) == 0:
                self.threshold_ = float(np.percentile(scores, 99.5))
                return self.threshold_

            p = precision[:-1]
            r = recall[:-1]
            denom = (beta**2) * p + r
            f_scores = np.where(denom > 0, (1.0 + beta**2) * p * r / denom, 0.0)
            best_idx = int(np.argmax(f_scores))
            self.threshold_ = float(thresholds[best_idx])
            return self.threshold_

        if metric == "youden":
            fpr, tpr, thresholds = roc_curve(y_val, scores)
            youden_j = tpr - fpr
            best_idx = int(np.argmax(youden_j))
            self.threshold_ = float(thresholds[best_idx])
            return self.threshold_

        raise ValueError(f"Unsupported metric '{metric}'. Choose 'f1', 'f2', or 'youden'.")

    def predict(self, X: np.ndarray, threshold: float | None = None) -> np.ndarray:
        """Predict binary anomaly labels (1 = fraud, 0 = normal)."""
        active_threshold = self.threshold_ if threshold is None else threshold
        if active_threshold is None:
            raise RuntimeError("No threshold set. Call fit() or tune_threshold() first.")
        errors = self.reconstruction_error(X)
        return (errors > active_threshold).astype(int)

    def save(self, path: str | Path) -> Path:
        """Persist trained detector to disk."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "PCAReconstructionDetector":
        """Load a persisted detector from disk."""
        return joblib.load(path)
