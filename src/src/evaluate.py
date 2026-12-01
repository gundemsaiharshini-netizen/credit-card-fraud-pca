"""Evaluation metrics and diagnostic visualizations for fraud detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    """Compute imbalanced classification metrics and confusion matrix breakdown."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, y_scores)),
        "pr_auc": float(average_precision_score(y_true, y_scores)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "support": {
            "normal": int(np.sum(y_true == 0)),
            "fraud": int(np.sum(y_true == 1)),
        },
    }


def plot_explained_variance(pca: PCA, output_path: str | Path) -> None:
    """Plot per-component and cumulative explained variance ratio."""
    ratios = pca.explained_variance_ratio_
    cum_ratios = np.cumsum(ratios)
    components = np.arange(1, len(ratios) + 1)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(components, ratios, alpha=0.65, color="#3b82f6", label="Individual Variance")
    ax.plot(components, cum_ratios, marker="o", color="#ef4444", linewidth=2, label="Cumulative Variance")
    ax.axhline(0.95, color="#64748b", linestyle="--", linewidth=1, label="95% Threshold")
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance Ratio")
    ax.set_title("PCA Explained Variance (Fitted on Normal Transactions)")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="best")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_reconstruction_errors(
    errors: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
    output_path: str | Path,
) -> None:
    """Plot log10 reconstruction error distribution for normal vs. fraud transactions."""
    eps = 1e-12
    log_normal = np.log10(errors[y_true == 0] + eps)
    log_fraud = np.log10(errors[y_true == 1] + eps)
    log_thresh = np.log10(threshold + eps)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.hist(log_normal, bins=60, density=True, alpha=0.6, color="#2563eb", label="Normal (Class = 0)")
    ax.hist(log_fraud, bins=40, density=True, alpha=0.65, color="#dc2626", label="Fraud (Class = 1)")
    ax.axvline(log_thresh, color="#111827", linestyle="--", linewidth=2, label=f"Threshold ({threshold:.4f})")
    ax.set_xlabel("log10(Reconstruction MSE)")
    ax.set_ylabel("Density")
    ax.set_title("PCA Reconstruction Error Distribution (Test Set)")
    ax.legend(loc="best")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_roc_and_pr_curves(
    model_scores: Dict[str, tuple[np.ndarray, np.ndarray]],
    output_path: str | Path,
) -> None:
    """Plot ROC and Precision-Recall curves for one or more models."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax_roc, ax_pr = axes

    for name, (y_true, y_scores) in model_scores.items():
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = roc_auc_score(y_true, y_scores)
        ax_roc.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {roc_auc:.4f})")

        precision, recall, _ = precision_recall_curve(y_true, y_scores)
        pr_auc = average_precision_score(y_true, y_scores)
        ax_pr.plot(recall, precision, linewidth=2, label=f"{name} (AP = {pr_auc:.4f})")

    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1)
    ax_roc.set_title("ROC Curve")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(alpha=0.25)

    ax_pr.set_title("Precision-Recall Curve")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="best")
    ax_pr.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_threshold_tradeoff(
    y_val: np.ndarray,
    val_scores: np.ndarray,
    selected_threshold: float,
    output_path: str | Path,
) -> None:
    """Plot Precision, Recall, and F1 across validation thresholds."""
    precision, recall, thresholds = precision_recall_curve(y_val, val_scores)
    p = precision[:-1]
    r = recall[:-1]
    denom = p + r
    f1 = np.where(denom > 0, 2.0 * p * r / denom, 0.0)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(thresholds, p, label="Precision", color="#2563eb", linewidth=1.8)
    ax.plot(thresholds, r, label="Recall", color="#16a34a", linewidth=1.8)
    ax.plot(thresholds, f1, label="F1 Score", color="#ea580c", linewidth=2.2)
    ax.axvline(selected_threshold, color="#111827", linestyle="--", linewidth=1.8, label=f"Selected ({selected_threshold:.4f})")
    ax.set_xscale("log")
    ax.set_xlabel("Reconstruction Error Threshold (log scale)")
    ax.set_ylabel("Score")
    ax.set_title("Validation Threshold Trade-off")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="best")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str | Path,
) -> None:
    """Plot confusion matrix heatmap for test predictions."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Normal (0)", "Fraud (1)"],
        yticklabels=["Normal (0)", "Fraud (1)"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix (Test Set)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
