# Credit Card Fraud Detection using PCA Reconstruction Error

An end-to-end unsupervised/semi-supervised anomaly detection project that detects fraudulent credit card transactions using **Principal Component Analysis (PCA) Reconstruction Error**.

## Core Idea

Fraudulent transactions typically account for `< 0.2%` of all credit card activity. Instead of relying solely on balanced class labels, **PCA Reconstruction Error** models the normal behavior subspace:

1. **Train only on legitimate (`Class = 0`) transactions**: Standardize features (`RobustScaler` or `StandardScaler`) and fit PCA with $k$ components capturing most of the normal variance (e.g., 95% explained variance or a fixed $k$).
2. **Project and reconstruct**: For any unseen transaction $\mathbf{x}$, project it into the $k$-dimensional principal subspace and reconstruct it back to the original feature space:
   $$\hat{\mathbf{x}} = \mathbf{W}_k \mathbf{W}_k^\top \mathbf{x}_{\text{scaled}}$$
3. **Compute Reconstruction Error**: Measure the squared reconstruction error (Mean Squared Error per sample):
   $$e(\mathbf{x}) = \frac{1}{d} \left\| \mathbf{x}_{\text{scaled}} - \hat{\mathbf{x}} \right\|_2^2$$
4. **Thresholding**: Transactions that violate the correlation structure learned from normal transactions yield high reconstruction errors and are flagged as anomalies when $e(\mathbf{x}) > \tau$.

> **Note on the Kaggle dataset (`creditcard.csv`)**: Features `V1`–`V28` are already PCA components from the original confidential features, while `Time` and `Amount` are unscaled. Applying a second PCA (with scaling) on `V1`–`V28` + `Amount`/`Time` still works effectively because normal transactions live on a lower-dimensional manifold inside the full space, whereas fraud disrupts those feature correlations.

---

## Project Structure

```text
credit-card-fraud-pca/
├── data/                         # Place Kaggle creditcard.csv here (optional)
├── notebooks/
│   └── fraud_detection_pca.ipynb # Interactive step-by-step notebook
├── outputs/                      # Generated metrics JSON & evaluation plots
├── src/
│   ├── __init__.py
│   ├── data_loader.py            # Kaggle CSV loader + synthetic imbalanced fallback
│   ├── pca_detector.py           # PCAReconstructionDetector model class
│   └── evaluate.py               # Metrics (PR-AUC, ROC-AUC, F1) & plots
├── app.py                        # Interactive Streamlit web dashboard
├── main.py                       # End-to-end CLI training & evaluation script
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Dataset (Optional: Kaggle `creditcard.csv`)
- Download the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place `creditcard.csv` inside `data/creditcard.csv`.
- **No dataset yet?** You can run the project immediately — if `data/creditcard.csv` is not found, `src/data_loader.py` automatically generates a realistic imbalanced synthetic dataset (~0.2% fraud rate) with subspace anomalies.

### 3. Run the CLI pipeline
Run with automatic synthetic fallback (or `data/creditcard.csv` if present):
```bash
python main.py
```

Run with explicit options:
```bash
python main.py --data-path data/creditcard.csv --n-components 0.95 --scaler robust --threshold-metric f1 --compare-baseline
```

### 4. Launch the interactive Web App (Streamlit)
```bash
streamlit run app.py
```

### CLI Options
| Argument | Default | Description |
|---|---|---|
| `--data-path` | `data/creditcard.csv` | Path to CSV dataset (falls back to synthetic if missing) |
| `--n-components` | `0.95` | PCA components (`int >= 1` for exact count, `float in (0,1)` for variance ratio) |
| `--scaler` | `robust` | Feature scaler: `robust` (`RobustScaler`) or `standard` (`StandardScaler`) |
| `--threshold-metric` | `f1` | Validation metric used to tune threshold: `f1`, `f2`, or `youden` |
| `--compare-baseline` | `False` | Also train & evaluate an `IsolationForest` baseline on normal data |
| `--output-dir` | `outputs` | Directory to save trained model, metrics JSON, and plots |

---

## Outputs Generated

After running `python main.py`, check `outputs/`:
- `pca_fraud_detector.joblib` — Saved scaler + PCA + tuned threshold
- `metrics.json` — ROC-AUC, PR-AUC (Average Precision), Precision, Recall, F1, F2, Confusion Matrix
- `explained_variance.png` — Scree & cumulative explained variance plot
- `reconstruction_error_dist.png` — Normal vs. Fraud log-error distributions with threshold line
- `roc_pr_curves.png` — ROC and Precision-Recall curves (with baseline comparison if enabled)
- `threshold_tradeoff.png` — Precision, Recall, and F1 vs. threshold curve
- `confusion_matrix.png` — Test set confusion matrix heatmap
