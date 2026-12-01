"""Dataset loading, synthetic fallback generation, and leak-free anomaly splits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class AnomalyDatasetSplits:
    """Container for anomaly detection splits.

    PCA is fit strictly on `X_train_normal` (Class == 0 only).
    `X_val`/`y_val` are used for threshold tuning, and `X_test`/`y_test`
    remain untouched until final evaluation.
    """

    X_train_normal: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    source: str


def generate_synthetic_fraud_data(
    n_samples: int = 30000,
    fraud_ratio: float = 0.002,
    n_features: int = 30,
    latent_dim: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a realistic imbalanced credit card transaction dataset.

    Normal transactions lie close to a `latent_dim`-dimensional linear subspace,
    while fraudulent transactions exhibit off-subspace deviations and shifted amounts.
    """
    if not 0.0 < fraud_ratio < 0.5:
        raise ValueError("fraud_ratio must be strictly between 0 and 0.5.")
    if latent_dim >= n_features:
        raise ValueError("latent_dim must be smaller than n_features.")

    rng = np.random.default_rng(random_state)
    n_fraud = max(10, int(round(n_samples * fraud_ratio)))
    n_normal = n_samples - n_fraud

    # Orthonormal basis for the normal transaction manifold
    raw_basis = rng.normal(size=(n_features - 2, latent_dim))
    basis, _ = np.linalg.qr(raw_basis)
    # Orthogonal complement basis used to inject off-manifold fraud anomalies
    full_q, _ = np.linalg.qr(rng.normal(size=(n_features - 2, n_features - 2)))
    ortho_basis = full_q[:, latent_dim:]

    # Normal transactions: low-rank latent factors + small Gaussian noise
    z_normal = rng.normal(loc=0.0, scale=1.0, size=(n_normal, latent_dim))
    v_normal = z_normal @ basis.T + rng.normal(scale=0.18, size=(n_normal, n_features - 2))
    time_normal = np.sort(rng.uniform(0, 172800, size=n_normal))
    amount_normal = np.exp(rng.normal(loc=3.5, scale=1.1, size=n_normal))

    # Fraudulent transactions: stronger off-subspace energy + heavier-tailed amounts
    z_fraud = rng.normal(loc=0.0, scale=1.2, size=(n_fraud, latent_dim))
    ortho_dim = ortho_basis.shape[1]
    off_subspace = rng.normal(loc=0.0, scale=1.35, size=(n_fraud, ortho_dim))
    v_fraud = (
        z_fraud @ basis.T
        + off_subspace @ ortho_basis.T
        + rng.normal(scale=0.25, size=(n_fraud, n_features - 2))
    )
    time_fraud = rng.uniform(0, 172800, size=n_fraud)
    amount_fraud = np.exp(rng.normal(loc=4.6, scale=1.4, size=n_fraud))

    v_all = np.vstack([v_normal, v_fraud])
    time_all = np.concatenate([time_normal, time_fraud])
    amount_all = np.concatenate([amount_normal, amount_fraud])
    labels = np.concatenate([np.zeros(n_normal, dtype=int), np.ones(n_fraud, dtype=int)])

    # Shuffle rows consistently
    perm = rng.permutation(n_samples)
    v_cols = [f"V{i}" for i in range(1, n_features - 1)]
    df = pd.DataFrame(v_all[perm], columns=v_cols)
    df.insert(0, "Time", time_all[perm])
    df["Amount"] = np.round(amount_all[perm], 2)
    df["Class"] = labels[perm]
    return df


def load_dataset(
    data_path: str | Path | None = None,
    target_col: str = "Class",
) -> Tuple[pd.DataFrame, str]:
    """Load credit card dataset from CSV, falling back to synthetic data if absent."""
    if data_path is not None:
        path = Path(data_path)
        if path.exists():
            df = pd.read_csv(path)
            if target_col not in df.columns:
                raise ValueError(f"Target column '{target_col}' not found in {path}.")
            df = df.dropna().reset_index(drop=True)
            return df, str(path)

    df = generate_synthetic_fraud_data()
    return df, "synthetic_generated"


def engineer_features(df: pd.DataFrame, target_col: str = "Class") -> Tuple[pd.DataFrame, np.ndarray]:
    """Prepare numeric feature matrix and binary labels.

    Applies log1p transform to skewed `Amount` if present and converts `Time`
    into cyclical 24-hour features (`Time_sin`, `Time_cos`) when present.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")

    y = df[target_col].astype(int).to_numpy()
    X_df = df.drop(columns=[target_col]).copy()

    if "Amount" in X_df.columns:
        X_df["Amount"] = np.log1p(np.clip(X_df["Amount"].to_numpy(), a_min=0.0, a_max=None))

    if "Time" in X_df.columns:
        seconds_in_day = 86400.0
        angle = 2.0 * np.pi * (X_df["Time"].to_numpy() % seconds_in_day) / seconds_in_day
        X_df["Time_sin"] = np.sin(angle)
        X_df["Time_cos"] = np.cos(angle)
        X_df = X_df.drop(columns=["Time"])

    return X_df, y


def prepare_anomaly_splits(
    df: pd.DataFrame,
    target_col: str = "Class",
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
) -> AnomalyDatasetSplits:
    """Create stratified train/val/test splits with normal-only training features."""
    X_df, y = engineer_features(df, target_col=target_col)
    feature_names = list(X_df.columns)
    X = X_df.to_numpy(dtype=np.float64)

    # First carve out the unseen test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # Split remaining data into train and validation
    relative_val_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=relative_val_size, stratify=y_temp, random_state=random_state
    )

    # Fit PCA strictly on normal (Class == 0) training transactions
    X_train_normal = X_train[y_train == 0]

    return AnomalyDatasetSplits(
        X_train_normal=X_train_normal,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        feature_names=feature_names,
        source="dataframe",
    )
