"""Interactive Streamlit web dashboard for Credit Card Fraud Detection via PCA Reconstruction Error."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.data_loader import (
    AnomalyDatasetSplits,
    generate_synthetic_fraud_data,
    load_dataset,
    prepare_anomaly_splits,
)
from src.evaluate import compute_metrics
from src.pca_detector import PCAReconstructionDetector

st.set_page_config(
    page_title="Credit Card Fraud Detection (PCA)",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def get_dataset(
    uploaded_bytes: bytes | None,
    use_synthetic: bool,
    n_samples: int,
    fraud_ratio: float,
) -> Tuple[pd.DataFrame, str]:
    """Load uploaded CSV, local data/creditcard.csv, or synthetic dataset."""
    if uploaded_bytes is not None:
        df = pd.read_csv(BytesIO(uploaded_bytes)).dropna().reset_index(drop=True)
        if "Class" not in df.columns:
            raise ValueError("Uploaded CSV must contain a 'Class' column (0 = Normal, 1 = Fraud).")
        return df, "Uploaded CSV"

    local_csv = Path("data/creditcard.csv")
    if not use_synthetic and local_csv.exists():
        df, src = load_dataset(local_csv)
        return df, src

    df = generate_synthetic_fraud_data(n_samples=n_samples, fraud_ratio=fraud_ratio, random_state=42)
    return df, "Synthetic Imbalanced Dataset"


@st.cache_resource(show_spinner=False)
def train_models(
    df_hash: int,
    df: pd.DataFrame,
    n_components: int | float,
    scaler_type: str,
    threshold_metric: str,
    run_baseline: bool,
) -> Dict[str, Any]:
    """Split data, fit PCA strictly on normal transactions, and optionally fit Isolation Forest."""
    splits: AnomalyDatasetSplits = prepare_anomaly_splits(df, random_state=42)

    detector = PCAReconstructionDetector(
        n_components=n_components,
        scaler_type=scaler_type,  # type: ignore[arg-type]
        random_state=42,
    )
    detector.fit(splits.X_train_normal)
    tuned_threshold = detector.tune_threshold(
        splits.X_val, splits.y_val, metric=threshold_metric  # type: ignore[arg-type]
    )

    val_scores = detector.reconstruction_error(splits.X_val)
    test_scores = detector.reconstruction_error(splits.X_test)

    # Per-feature squared reconstruction errors on test set for explainability
    X_test_scaled = detector.scaler_.transform(splits.X_test)
    X_test_recon = detector.pca_.inverse_transform(detector.pca_.transform(X_test_scaled))
    test_feature_sq_err = (X_test_scaled - X_test_recon) ** 2

    baseline_data = None
    if run_baseline:
        iso = IsolationForest(n_estimators=150, contamination="auto", random_state=42, n_jobs=-1)
        iso.fit(splits.X_train_normal)
        iso_val = -iso.decision_function(splits.X_val)
        iso_test = -iso.decision_function(splits.X_test)
        p, r, t = precision_recall_curve(splits.y_val, iso_val)
        if len(t) > 0:
            beta = 2.0 if threshold_metric == "f2" else 1.0
            denom = (beta**2) * p[:-1] + r[:-1]
            f_sc = np.where(denom > 0, (1.0 + beta**2) * p[:-1] * r[:-1] / denom, 0.0)
            iso_thresh = float(t[int(np.argmax(f_sc))])
        else:
            iso_thresh = float(np.percentile(iso_val, 99.5))
        iso_pred = (iso_test > iso_thresh).astype(int)
        baseline_data = {
            "scores": iso_test,
            "metrics": compute_metrics(splits.y_test, iso_test, iso_pred),
        }

    return {
        "splits": splits,
        "detector": detector,
        "tuned_threshold": tuned_threshold,
        "val_scores": val_scores,
        "test_scores": test_scores,
        "test_feature_sq_err": test_feature_sq_err,
        "baseline": baseline_data,
    }


def main() -> None:
    st.title("🛡️ Credit Card Fraud Detection — PCA Reconstruction Error")
    st.caption(
        "Unsupervised/semi-supervised anomaly detection trained exclusively on legitimate transactions."
    )

    # --- Sidebar ---
    st.sidebar.header("1. Dataset")
    uploaded_file = st.sidebar.file_uploader("Upload CSV (optional, requires 'Class' column)", type=["csv"])
    local_exists = Path("data/creditcard.csv").exists()
    use_synthetic = st.sidebar.checkbox(
        "Use synthetic data generator",
        value=not local_exists,
        disabled=uploaded_file is not None,
    )
    n_samples = st.sidebar.slider("Synthetic rows", 5000, 50000, 20000, step=5000, disabled=not use_synthetic)
    fraud_pct = st.sidebar.slider("Synthetic fraud %", 0.1, 2.0, 0.3, step=0.1, disabled=not use_synthetic)

    st.sidebar.header("2. PCA Model Settings")
    scaler_type = st.sidebar.selectbox("Feature Scaler", ["robust", "standard"], index=0)
    comp_mode = st.sidebar.radio("PCA Component Selection", ["Variance Ratio", "Fixed Count"], horizontal=True)
    if comp_mode == "Variance Ratio":
        n_components: int | float = st.sidebar.slider("Explained Variance Target", 0.50, 0.99, 0.95, step=0.01)
    else:
        n_components = st.sidebar.slider("Number of Components", 2, 25, 10, step=1)

    threshold_metric = st.sidebar.selectbox("Threshold Tuning Metric", ["f1", "f2", "youden"], index=0)
    run_baseline = st.sidebar.checkbox("Compare with Isolation Forest", value=True)

    try:
        uploaded_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
        df, data_source = get_dataset(uploaded_bytes, use_synthetic, n_samples, fraud_pct / 100.0)
    except Exception as exc:
        st.error(f"Failed to load dataset: {exc}")
        st.stop()

    df_hash = hash((data_source, len(df), int(df["Class"].sum())))
    with st.spinner("Training PCA on normal transactions..."):
        bundle = train_models(df_hash, df, n_components, scaler_type, threshold_metric, run_baseline)

    splits: AnomalyDatasetSplits = bundle["splits"]
    detector: PCAReconstructionDetector = bundle["detector"]
    tuned_threshold: float = bundle["tuned_threshold"]
    test_scores: np.ndarray = bundle["test_scores"]
    val_scores: np.ndarray = bundle["val_scores"]
    test_feature_sq_err: np.ndarray = bundle["test_feature_sq_err"]
    baseline = bundle["baseline"]

    # Interactive threshold override in sidebar
    st.sidebar.header("3. Live Threshold Control")
    use_custom_thresh = st.sidebar.checkbox("Override threshold manually", value=False)
    min_t = float(np.percentile(test_scores, 50))
    max_t = float(np.percentile(test_scores, 99.9))
    if use_custom_thresh:
        active_threshold = st.sidebar.slider(
            "Reconstruction MSE Threshold",
            min_value=min_t,
            max_value=max(max_t, tuned_threshold * 1.5),
            value=min(tuned_threshold, max(max_t, tuned_threshold * 1.5)),
            format="%.4f",
        )
    else:
        active_threshold = tuned_threshold
        st.sidebar.info(f"Auto-tuned threshold ({threshold_metric}): `{active_threshold:.5f}`")

    test_pred = (test_scores > active_threshold).astype(int)
    metrics = compute_metrics(splits.y_test, test_scores, test_pred)

    # Top dataset summary bar
    st.info(
        f"**Source:** `{data_source}` | **Total:** {len(df):,} rows | "
        f"**Fraud Rate:** {df['Class'].mean()*100:.3f}% | "
        f"**PCA Components Kept:** {detector.pca_.n_components_} / {splits.X_train_normal.shape[1]} "
        f"({detector.pca_.explained_variance_ratio_.sum()*100:.1f}% variance)"
    )

    tab_overview, tab_charts, tab_flagged, tab_live = st.tabs(
        ["📊 Overview & Metrics", "📈 Diagnostic Plots", "🔍 Flagged Transactions", "🧪 Live Fraud Tester"]
    )

    # --- TAB 1: OVERVIEW ---
    with tab_overview:
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
        c2.metric("PR-AUC", f"{metrics['pr_auc']:.4f}")
        c3.metric("Precision", f"{metrics['precision']:.4f}")
        c4.metric("Recall", f"{metrics['recall']:.4f}")
        c5.metric("F1 Score", f"{metrics['f1']:.4f}")
        c6.metric("F2 Score", f"{metrics['f2']:.4f}")

        col_left, col_right = st.columns([1, 1.3])
        with col_left:
            st.subheader("Test Confusion Matrix")
            cm = confusion_matrix(splits.y_test, test_pred, labels=[0, 1])
            fig_cm, ax_cm = plt.subplots(figsize=(4.8, 3.8))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                xticklabels=["Normal (0)", "Fraud (1)"],
                yticklabels=["Normal (0)", "Fraud (1)"],
                ax=ax_cm,
            )
            ax_cm.set_xlabel("Predicted")
            ax_cm.set_ylabel("Actual")
            fig_cm.tight_layout()
            st.pyplot(fig_cm)
            plt.close(fig_cm)

        with col_right:
            st.subheader("Model Comparison")
            rows = [
                {
                    "Model": "PCA Reconstruction Error",
                    "ROC-AUC": round(metrics["roc_auc"], 4),
                    "PR-AUC": round(metrics["pr_auc"], 4),
                    "Precision": round(metrics["precision"], 4),
                    "Recall": round(metrics["recall"], 4),
                    "F1": round(metrics["f1"], 4),
                    "F2": round(metrics["f2"], 4),
                }
            ]
            if baseline is not None:
                bm = baseline["metrics"]
                rows.append(
                    {
                        "Model": "Isolation Forest (Baseline)",
                        "ROC-AUC": round(bm["roc_auc"], 4),
                        "PR-AUC": round(bm["pr_auc"], 4),
                        "Precision": round(bm["precision"], 4),
                        "Recall": round(bm["recall"], 4),
                        "F1": round(bm["f1"], 4),
                        "F2": round(bm["f2"], 4),
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            cm_d = metrics["confusion_matrix"]
            st.markdown(
                f"- **True Positives (Fraud caught):** `{cm_d['tp']}`\n"
                f"- **False Negatives (Fraud missed):** `{cm_d['fn']}`\n"
                f"- **False Positives (False alarms):** `{cm_d['fp']}`\n"
                f"- **True Negatives (Normal cleared):** `{cm_d['tn']:,}`"
            )

    # --- TAB 2: CHARTS ---
    with tab_charts:
        r1c1, r1c2 = st.columns(2)

        with r1c1:
            st.subheader("PCA Explained Variance")
            ratios = detector.pca_.explained_variance_ratio_
            fig_var, ax_var = plt.subplots(figsize=(6.5, 4))
            comp_idx = np.arange(1, len(ratios) + 1)
            ax_var.bar(comp_idx, ratios, alpha=0.65, color="#3b82f6", label="Individual")
            ax_var.plot(comp_idx, np.cumsum(ratios), marker="o", color="#ef4444", label="Cumulative")
            ax_var.axhline(0.95, color="#64748b", linestyle="--", linewidth=1)
            ax_var.set_xlabel("Principal Component")
            ax_var.set_ylabel("Explained Variance Ratio")
            ax_var.legend()
            ax_var.grid(alpha=0.25)
            fig_var.tight_layout()
            st.pyplot(fig_var)
            plt.close(fig_var)

        with r1c2:
            st.subheader("Reconstruction Error Distribution (Test Set)")
            eps = 1e-12
            fig_err, ax_err = plt.subplots(figsize=(6.5, 4))
            ax_err.hist(
                np.log10(test_scores[splits.y_test == 0] + eps),
                bins=55,
                density=True,
                alpha=0.6,
                color="#2563eb",
                label="Normal (0)",
            )
            ax_err.hist(
                np.log10(test_scores[splits.y_test == 1] + eps),
                bins=35,
                density=True,
                alpha=0.65,
                color="#dc2626",
                label="Fraud (1)",
            )
            ax_err.axvline(
                np.log10(active_threshold + eps),
                color="#111827",
                linestyle="--",
                linewidth=2,
                label=f"Threshold ({active_threshold:.4f})",
            )
            ax_err.set_xlabel("log10(Reconstruction MSE)")
            ax_err.set_ylabel("Density")
            ax_err.legend()
            ax_err.grid(alpha=0.25)
            fig_err.tight_layout()
            st.pyplot(fig_err)
            plt.close(fig_err)

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            st.subheader("Precision-Recall & ROC Curves")
            fig_cur, axes_cur = plt.subplots(1, 2, figsize=(8.5, 3.8))
            fpr, tpr, _ = roc_curve(splits.y_test, test_scores)
            axes_cur[0].plot(fpr, tpr, label=f"PCA ({roc_auc_score(splits.y_test, test_scores):.3f})")
            prec, rec, _ = precision_recall_curve(splits.y_test, test_scores)
            axes_cur[1].plot(rec, prec, label=f"PCA ({average_precision_score(splits.y_test, test_scores):.3f})")

            if baseline is not None:
                b_scores = baseline["scores"]
                b_fpr, b_tpr, _ = roc_curve(splits.y_test, b_scores)
                axes_cur[0].plot(b_fpr, b_tpr, linestyle="--", label=f"IsoForest ({roc_auc_score(splits.y_test, b_scores):.3f})")
                b_prec, b_rec, _ = precision_recall_curve(splits.y_test, b_scores)
                axes_cur[1].plot(b_rec, b_prec, linestyle="--", label=f"IsoForest ({average_precision_score(splits.y_test, b_scores):.3f})")

            axes_cur[0].plot([0, 1], [0, 1], ":", color="gray")
            axes_cur[0].set_title("ROC Curve")
            axes_cur[0].set_xlabel("FPR")
            axes_cur[0].set_ylabel("TPR")
            axes_cur[0].legend(fontsize=8)
            axes_cur[0].grid(alpha=0.25)

            axes_cur[1].set_title("Precision-Recall Curve")
            axes_cur[1].set_xlabel("Recall")
            axes_cur[1].set_ylabel("Precision")
            axes_cur[1].legend(fontsize=8)
            axes_cur[1].grid(alpha=0.25)
            fig_cur.tight_layout()
            st.pyplot(fig_cur)
            plt.close(fig_cur)

        with r2c2:
            st.subheader("Validation Threshold Trade-off")
            vp, vr, vt = precision_recall_curve(splits.y_val, val_scores)
            p_v, r_v = vp[:-1], vr[:-1]
            denom = p_v + r_v
            f1_v = np.where(denom > 0, 2.0 * p_v * r_v / denom, 0.0)
            fig_tr, ax_tr = plt.subplots(figsize=(6.5, 3.8))
            ax_tr.plot(vt, p_v, label="Precision", color="#2563eb")
            ax_tr.plot(vt, r_v, label="Recall", color="#16a34a")
            ax_tr.plot(vt, f1_v, label="F1", color="#ea580c", linewidth=2)
            ax_tr.axvline(active_threshold, color="#111827", linestyle="--", label="Active Threshold")
            ax_tr.set_xscale("log")
            ax_tr.set_xlabel("Threshold (log scale)")
            ax_tr.set_ylabel("Score")
            ax_tr.set_ylim(0, 1.05)
            ax_tr.legend(fontsize=8)
            ax_tr.grid(alpha=0.25)
            fig_tr.tight_layout()
            st.pyplot(fig_tr)
            plt.close(fig_tr)

    # --- TAB 3: FLAGGED TRANSACTIONS & EXPLAINABILITY ---
    with tab_flagged:
        st.subheader("Highest Reconstruction Error Transactions (Test Set)")
        summary_df = pd.DataFrame(
            {
                "Test_Index": np.arange(len(splits.y_test)),
                "Actual_Label": np.where(splits.y_test == 1, "Fraud", "Normal"),
                "Predicted_Label": np.where(test_pred == 1, "Fraud", "Normal"),
                "Reconstruction_MSE": test_scores,
            }
        ).sort_values("Reconstruction_MSE", ascending=False)

        top_n = st.slider("Show top N suspicious transactions", 10, 100, 25)
        st.dataframe(summary_df.head(top_n), use_container_width=True, hide_index=True)

        st.subheader("Feature-Level Reconstruction Error Breakdown")
        selected_idx = st.selectbox(
            "Inspect Test_Index to see which features triggered the anomaly score:",
            summary_df.head(top_n)["Test_Index"].tolist(),
        )
        feat_err = test_feature_sq_err[int(selected_idx)]
        feat_df = pd.DataFrame(
            {"Feature": splits.feature_names, "Squared_Error": feat_err}
        ).sort_values("Squared_Error", ascending=False).head(10)

        fig_feat, ax_feat = plt.subplots(figsize=(8, 3.5))
        sns.barplot(data=feat_df, x="Squared_Error", y="Feature", color="#ef4444", ax=ax_feat)
        ax_feat.set_title(
            f"Top 10 Anomalous Features for Test Row #{selected_idx} "
            f"(Total MSE = {test_scores[int(selected_idx)]:.4f})"
        )
        fig_feat.tight_layout()
        st.pyplot(fig_feat)
        plt.close(fig_feat)

    # --- TAB 4: LIVE TRANSACTION TESTER ---
    with tab_live:
        st.subheader("Simulate & Score a Transaction in Real Time")
        col_a, col_b = st.columns([1, 1.2])

        with col_a:
            seed_type = st.radio(
                "Start from a real test sample:",
                ["Legitimate (Class = 0)", "Fraudulent (Class = 1)"],
                horizontal=True,
            )
            pool_idx = np.where(splits.y_test == (0 if "Legitimate" in seed_type else 1))[0]
            sample_choice = st.slider("Sample index in pool", 0, max(0, len(pool_idx) - 1), 0)
            row_idx = int(pool_idx[sample_choice])
            base_vec = splits.X_test[row_idx].copy()

            st.markdown("**Perturb features to test model sensitivity:**")
            amount_shift = st.slider("Shift log(Amount) feature", -3.0, 6.0, 0.0, step=0.25)
            anomaly_noise = st.slider("Inject random off-manifold perturbation", 0.0, 4.0, 0.0, step=0.2)

            modified_vec = base_vec.copy()
            if "Amount" in splits.feature_names:
                amt_idx = splits.feature_names.index("Amount")
                modified_vec[amt_idx] += amount_shift
            if anomaly_noise > 0:
                rng = np.random.default_rng(123)
                modified_vec += rng.normal(0.0, anomaly_noise, size=modified_vec.shape)

        with col_b:
            score = float(detector.reconstruction_error(modified_vec.reshape(1, -1))[0])
            is_fraud = score > active_threshold

            if is_fraud:
                st.error(f"### 🚨 ALERT: Flagged as FRAUD\nReconstruction MSE: `{score:.5f}` > Threshold `{active_threshold:.5f}`")
            else:
                st.success(f"### ✅ LEGITIMATE: Normal Transaction\nReconstruction MSE: `{score:.5f}` ≤ Threshold `{active_threshold:.5f}`")

            ratio_to_thresh = score / max(active_threshold, 1e-9)
            st.progress(min(1.0, ratio_to_thresh / 2.0), text=f"Anomaly Score Ratio: {ratio_to_thresh:.2f}x of threshold")

            # Feature contribution for the simulated vector
            scaled_v = detector.scaler_.transform(modified_vec.reshape(1, -1))
            recon_v = detector.pca_.inverse_transform(detector.pca_.transform(scaled_v))
            sq_v = ((scaled_v - recon_v) ** 2).ravel()
            top_k = pd.DataFrame({"Feature": splits.feature_names, "Squared_Error": sq_v}).sort_values(
                "Squared_Error", ascending=False
            ).head(8)
            st.markdown("**Top Contributing Features:**")
            st.bar_chart(top_k.set_index("Feature"))


if __name__ == "__main__":
    main()
