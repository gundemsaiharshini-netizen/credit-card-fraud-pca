"""End-to-end training and evaluation CLI for PCA-based Credit Card Fraud Detection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_curve

from src.data_loader import load_dataset, prepare_anomaly_splits
from src.evaluate import (
    compute_metrics,
    plot_confusion_matrix,
    plot_explained_variance,
    plot_reconstruction_errors,
    plot_roc_and_pr_curves,
    plot_threshold_tradeoff,
)
from src.pca_detector import PCAReconstructionDetector


def parse_n_components(value: str) -> int | float:
    """Parse --n-components into either an integer count or a variance ratio float."""
    num = float(value)
    if num >= 1.0:
        if not num.is_integer():
            raise argparse.ArgumentTypeError("--n-components >= 1 must be an integer.")
        return int(num)
    if num <= 0.0:
        raise argparse.ArgumentTypeError("--n-components must be positive.")
    return num


def tune_binary_threshold(y_val: np.ndarray, val_scores: np.ndarray, beta: float = 1.0) -> float:
    """Find threshold maximizing F-beta score on validation scores."""
    precision, recall, thresholds = precision_recall_curve(y_val, val_scores)
    if len(thresholds) == 0:
        return float(np.percentile(val_scores, 99.5))
    p = precision[:-1]
    r = recall[:-1]
    denom = (beta**2) * p + r
    f_scores = np.where(denom > 0, (1.0 + beta**2) * p * r / denom, 0.0)
    return float(thresholds[int(np.argmax(f_scores))])


def run_isolation_forest_baseline(
    X_train_normal: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    beta: float,
    random_state: int,
) -> tuple[Dict[str, Any], np.ndarray]:
    """Train Isolation Forest on normal transactions as a benchmark."""
    iso = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=random_state,
        n_jobs=-1,
    )
    iso.fit(X_train_normal)

    # Negate decision_function so higher values mean more anomalous
    val_scores = -iso.decision_function(X_val)
    test_scores = -iso.decision_function(X_test)
    threshold = tune_binary_threshold(y_val, val_scores, beta=beta)
    test_pred = (test_scores > threshold).astype(int)
    metrics = compute_metrics(y_test, test_scores, test_pred)
    metrics["threshold"] = threshold
    return metrics, test_scores


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Credit Card Fraud Detection using PCA Reconstruction Error"
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/creditcard.csv",
        help="Path to Kaggle creditcard.csv (falls back to synthetic data if missing).",
    )
    parser.add_argument(
        "--n-components",
        type=parse_n_components,
        default=0.95,
        help="Number of PCA components (int >= 1) or variance ratio (0 < float < 1).",
    )
    parser.add_argument(
        "--scaler",
        choices=["robust", "standard"],
        default="robust",
        help="Feature scaler fitted on normal transactions.",
    )
    parser.add_argument(
        "--threshold-metric",
        choices=["f1", "f2", "youden"],
        default="f1",
        help="Validation criterion for choosing the reconstruction error threshold.",
    )
    parser.add_argument(
        "--compare-baseline",
        action="store_true",
        help="Also run an Isolation Forest baseline on the same normal-only training split.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to save model artifacts, metrics JSON, and plots.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset and create leak-free splits
    df, data_source = load_dataset(args.data_path)
    splits = prepare_anomaly_splits(df, random_state=args.random_state)

    print(f"Dataset source     : {data_source}")
    print(f"Total rows         : {len(df):,} (Fraud: {int(df['Class'].sum()):,}, {df['Class'].mean()*100:.3f}%)")
    print(f"Train normal rows  : {len(splits.X_train_normal):,}")
    print(f"Validation rows    : {len(splits.X_val):,} (Fraud: {int(splits.y_val.sum()):,})")
    print(f"Test rows          : {len(splits.X_test):,} (Fraud: {int(splits.y_test.sum()):,})")

    # 2. Fit PCA Reconstruction Detector strictly on normal transactions
    detector = PCAReconstructionDetector(
        n_components=args.n_components,
        scaler_type=args.scaler,
        random_state=args.random_state,
    )
    detector.fit(splits.X_train_normal)
    threshold = detector.tune_threshold(splits.X_val, splits.y_val, metric=args.threshold_metric)

    print(f"\nPCA Components Kept: {detector.pca_.n_components_} / {splits.X_train_normal.shape[1]}")
    print(f"Explained Variance : {detector.pca_.explained_variance_ratio_.sum()*100:.2f}%")
    print(f"Tuned Threshold    : {threshold:.6f} (metric={args.threshold_metric})")

    # 3. Evaluate on unseen test set
    val_scores = detector.reconstruction_error(splits.X_val)
    test_scores = detector.reconstruction_error(splits.X_test)
    test_pred = detector.predict(splits.X_test)
    pca_metrics = compute_metrics(splits.y_test, test_scores, test_pred)
    pca_metrics["threshold"] = threshold
    pca_metrics["n_components_kept"] = int(detector.pca_.n_components_)
    pca_metrics["explained_variance_ratio_sum"] = float(detector.pca_.explained_variance_ratio_.sum())

    results: Dict[str, Any] = {
        "data_source": data_source,
        "config": {
            "n_components": args.n_components,
            "scaler": args.scaler,
            "threshold_metric": args.threshold_metric,
            "random_state": args.random_state,
        },
        "pca_reconstruction": pca_metrics,
    }

    curve_inputs = {"PCA Reconstruction Error": (splits.y_test, test_scores)}

    if args.compare_baseline:
        beta = 2.0 if args.threshold_metric == "f2" else 1.0
        iso_metrics, iso_scores = run_isolation_forest_baseline(
            splits.X_train_normal,
            splits.X_val,
            splits.y_val,
            splits.X_test,
            splits.y_test,
            beta=beta,
            random_state=args.random_state,
        )
        results["isolation_forest_baseline"] = iso_metrics
        curve_inputs["Isolation Forest"] = (splits.y_test, iso_scores)

    # 4. Save artifacts and diagnostic plots
    detector.save(output_dir / "pca_fraud_detector.joblib")
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    plot_explained_variance(detector.pca_, output_dir / "explained_variance.png")
    plot_reconstruction_errors(test_scores, splits.y_test, threshold, output_dir / "reconstruction_error_dist.png")
    plot_roc_and_pr_curves(curve_inputs, output_dir / "roc_pr_curves.png")
    plot_threshold_tradeoff(splits.y_val, val_scores, threshold, output_dir / "threshold_tradeoff.png")
    plot_confusion_matrix(splits.y_test, test_pred, output_dir / "confusion_matrix.png")

    print("\n=== Test Set Results (PCA Reconstruction Error) ===")
    print(f"ROC-AUC   : {pca_metrics['roc_auc']:.4f}")
    print(f"PR-AUC    : {pca_metrics['pr_auc']:.4f}")
    print(f"Precision : {pca_metrics['precision']:.4f}")
    print(f"Recall    : {pca_metrics['recall']:.4f}")
    print(f"F1 Score  : {pca_metrics['f1']:.4f}")
    print(f"F2 Score  : {pca_metrics['f2']:.4f}")
    print(f"CM (TN/FP/FN/TP): {pca_metrics['confusion_matrix']}")

    if "isolation_forest_baseline" in results:
        iso = results["isolation_forest_baseline"]
        print("\n=== Test Set Results (Isolation Forest Baseline) ===")
        print(f"ROC-AUC   : {iso['roc_auc']:.4f}")
        print(f"PR-AUC    : {iso['pr_auc']:.4f}")
        print(f"Precision : {iso['precision']:.4f}")
        print(f"Recall    : {iso['recall']:.4f}")
        print(f"F1 Score  : {iso['f1']:.4f}")

    print(f"\nSaved model, metrics.json, and plots to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
