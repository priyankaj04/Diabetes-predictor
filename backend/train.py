"""
train.py
========
End-to-end training pipeline for Diabetes Prediction.

What this script does:
1. Loads the Pima Indians Diabetes dataset
2. Exploratory Data Analysis (EDA)
3. Preprocessing (handle zeros, feature scaling)
4. Train/test split
5. Trains Logistic Regression from scratch
6. Evaluates with classification metrics
7. Compares against sklearn's implementation
8. Saves the trained model

Dataset: Pima Indians Diabetes Database
- 768 female patients, all Pima Indian heritage, age >= 21
- 8 medical features → predict diabetes (1) or not (0)
- Source: National Institute of Diabetes and Digestive and Kidney Diseases

Features:
---------
1. Pregnancies              — Number of times pregnant
2. Glucose                  — Plasma glucose concentration (2hr oral glucose tolerance test)
3. BloodPressure            — Diastolic blood pressure (mm Hg)
4. SkinThickness            — Triceps skin fold thickness (mm)
5. Insulin                  — 2-Hour serum insulin (mu U/ml)
6. BMI                      — Body mass index (weight_kg / height_m²)
7. DiabetesPedigreeFunction — Diabetes pedigree function (genetic risk score)
8. Age                      — Age in years

Target: Outcome — 0 (no diabetes) or 1 (diabetes)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
import joblib

from logistic_regression import LogisticRegression

# ═══════════════════════════════════════════════════════════════════════════
# PHASE 1: LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════

print("=" * 60)
print("  PHASE 1: LOADING DATA")
print("=" * 60)

# Column names for the Pima Indians Diabetes dataset
columns = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"
]

# Load the dataset
# The Pima Indians Diabetes dataset is bundled in data/ directory
data_path = os.path.join(os.path.dirname(__file__), "..", "data", "diabetes.csv")

if os.path.exists(data_path):
    df = pd.read_csv(data_path)
else:
    # Fallback: try to download from a reliable source
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    try:
        df = pd.read_csv(url, header=None, names=columns)
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        df.to_csv(data_path, index=False)
        print(f"  Downloaded and saved to {data_path}")
    except Exception as e:
        print(f"  Could not download dataset: {e}")
        print("  Please place diabetes.csv in the data/ directory.")
        exit(1)

print(f"\n  Dataset shape: {df.shape}")
print(f"  Samples: {df.shape[0]}, Features: {df.shape[1] - 1}")
print(f"\n  First 5 rows:")
print(df.head().to_string(index=False))

# ═══════════════════════════════════════════════════════════════════════════
# PHASE 2: EXPLORATORY DATA ANALYSIS (EDA)
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("  PHASE 2: EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# --- Class distribution ---
class_counts = df["Outcome"].value_counts()
print(f"\n  Class distribution:")
print(f"    Not diabetic (0): {class_counts[0]}  ({class_counts[0]/len(df)*100:.1f}%)")
print(f"    Diabetic     (1): {class_counts[1]}  ({class_counts[1]/len(df)*100:.1f}%)")
print(f"    Ratio: {class_counts[0]/class_counts[1]:.2f}:1")

# --- Basic statistics ---
print(f"\n  Feature statistics:")
print(df.describe().round(2).to_string())

# --- Check for suspicious zeros ---
# In this dataset, 0 values in Glucose, BloodPressure, SkinThickness,
# Insulin, and BMI are actually missing values (a person can't have 0 BMI)
zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
print(f"\n  Suspicious zeros (likely missing values):")
for col in zero_cols:
    n_zeros = (df[col] == 0).sum()
    pct = n_zeros / len(df) * 100
    print(f"    {col:<30} {n_zeros:>4} zeros  ({pct:.1f}%)")

# --- Save EDA plots ---
plots_dir = os.path.join(os.path.dirname(__file__), "..", "data", "plots")
os.makedirs(plots_dir, exist_ok=True)

# Plot 1: Class distribution
fig, ax = plt.subplots(figsize=(6, 4))
colors = ["#2ecc71", "#e74c3c"]
bars = ax.bar(["Not Diabetic (0)", "Diabetic (1)"], class_counts.values, color=colors)
ax.set_ylabel("Count")
ax.set_title("Class Distribution — Pima Indians Diabetes")
for bar, count in zip(bars, class_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            str(count), ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "01_class_distribution.png"), dpi=150)
plt.close()

# Plot 2: Feature distributions by class
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
features = [c for c in df.columns if c != "Outcome"]
for idx, (feature, ax) in enumerate(zip(features, axes.flat)):
    for outcome, color, label in [(0, "#2ecc71", "No Diabetes"), (1, "#e74c3c", "Diabetes")]:
        subset = df[df["Outcome"] == outcome][feature]
        ax.hist(subset, bins=25, alpha=0.6, color=color, label=label, edgecolor="white")
    ax.set_title(feature, fontsize=10, fontweight="bold")
    ax.legend(fontsize=7)
plt.suptitle("Feature Distributions by Diabetes Outcome", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "02_feature_distributions.png"), dpi=150)
plt.close()

# Plot 3: Correlation heatmap
fig, ax = plt.subplots(figsize=(10, 8))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, ax=ax, square=True, linewidths=0.5)
ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "03_correlation_heatmap.png"), dpi=150)
plt.close()

print(f"\n  EDA plots saved to {plots_dir}/")

# ═══════════════════════════════════════════════════════════════════════════
# PHASE 3: PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("  PHASE 3: PREPROCESSING")
print("=" * 60)

# --- Handle missing values (zeros → median) ---
# Replace 0s with NaN, then fill with column median
# Why median and not mean? Median is robust to outliers.
df_clean = df.copy()
for col in zero_cols:
    df_clean[col] = df_clean[col].replace(0, np.nan)
    median_val = df_clean[col].median()
    df_clean[col] = df_clean[col].fillna(median_val)
    print(f"  {col}: replaced zeros with median = {median_val:.1f}")

# --- Split features and target ---
X = df_clean.drop("Outcome", axis=1).values  # shape: (768, 8)
y = df_clean["Outcome"].values                # shape: (768,)
feature_names = [c for c in df_clean.columns if c != "Outcome"]

print(f"\n  X shape: {X.shape}")
print(f"  y shape: {y.shape}")

# --- Train/Test Split (80/20) ---
# Manual split — no sklearn needed
np.random.seed(42)  # Reproducibility
shuffle_idx = np.random.permutation(len(X))
split_point = int(0.8 * len(X))

X_train = X[shuffle_idx[:split_point]]
X_test = X[shuffle_idx[split_point:]]
y_train = y[shuffle_idx[:split_point]]
y_test = y[shuffle_idx[split_point:]]

print(f"\n  Train set: {X_train.shape[0]} samples")
print(f"  Test set:  {X_test.shape[0]} samples")
print(f"  Train class balance: {np.mean(y_train):.2%} diabetic")
print(f"  Test class balance:  {np.mean(y_test):.2%} diabetic")

# --- Feature Scaling (Standardization) ---
# z = (x - mean) / std
# Same as StandardScaler — but done manually so you see the math
train_mean = X_train.mean(axis=0)
train_std = X_train.std(axis=0)

# IMPORTANT: fit on train, transform both train AND test
# Never fit the scaler on test data — that's data leakage
X_train_scaled = (X_train - train_mean) / train_std
X_test_scaled = (X_test - train_mean) / train_std

print(f"\n  Scaling: mean={train_mean.round(2)}")
print(f"  Scaling: std ={train_std.round(2)}")
print(f"  After scaling — X_train mean: {X_train_scaled.mean(axis=0).round(4)}")
print(f"  After scaling — X_train std:  {X_train_scaled.std(axis=0).round(4)}")

# ═══════════════════════════════════════════════════════════════════════════
# PHASE 4: TRAIN THE MODEL
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("  PHASE 4: TRAINING LOGISTIC REGRESSION (FROM SCRATCH)")
print("=" * 60)

model = LogisticRegression(learning_rate=0.1, n_iterations=2000)
print(f"\n  Hyperparameters: lr={model.learning_rate}, iterations={model.n_iterations}")
print(f"  Training...\n")

model.fit(X_train_scaled, y_train)
model.summary(feature_names)

# Plot learning curve
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(model.cost_history, color="#3498db", linewidth=1.5)
ax.set_xlabel("Iteration")
ax.set_ylabel("Cost (Binary Cross-Entropy)")
ax.set_title("Training — Learning Curve")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "04_learning_curve.png"), dpi=150)
plt.close()

# ═══════════════════════════════════════════════════════════════════════════
# PHASE 5: EVALUATION
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("  PHASE 5: EVALUATION")
print("=" * 60)

# --- Predictions ---
y_train_pred = model.predict(X_train_scaled)
y_test_pred = model.predict(X_test_scaled)
y_test_proba = model.predict_proba(X_test_scaled)

# --- Metrics (computed manually) ---
def compute_metrics(y_true, y_pred):
    """
    Compute classification metrics from scratch.
    
    Confusion Matrix:
                      Predicted 0    Predicted 1
    Actual 0      TN (correct)    FP (false alarm)
    Actual 1      FN (missed)     TP (correct)
    
    Accuracy  = (TP + TN) / total
    Precision = TP / (TP + FP)   → "of all predicted diabetic, how many truly are?"
    Recall    = TP / (TP + FN)   → "of all actually diabetic, how many did we catch?"
    F1        = 2 · (P · R) / (P + R)  → harmonic mean of precision and recall
    """
    TP = np.sum((y_pred == 1) & (y_true == 1))
    TN = np.sum((y_pred == 0) & (y_true == 0))
    FP = np.sum((y_pred == 1) & (y_true == 0))
    FN = np.sum((y_pred == 0) & (y_true == 1))

    accuracy = (TP + TN) / (TP + TN + FP + FN)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": {"TP": int(TP), "TN": int(TN), "FP": int(FP), "FN": int(FN)}
    }

train_metrics = compute_metrics(y_train, y_train_pred)
test_metrics = compute_metrics(y_test, y_test_pred)

print(f"\n  {'Metric':<20} {'Train':>10} {'Test':>10}")
print(f"  {'-'*42}")
for metric in ["accuracy", "precision", "recall", "f1_score"]:
    print(f"  {metric:<20} {train_metrics[metric]:>10.4f} {test_metrics[metric]:>10.4f}")

cm = test_metrics["confusion_matrix"]
print(f"\n  Confusion Matrix (Test Set):")
print(f"                    Predicted 0    Predicted 1")
print(f"    Actual 0     {cm['TN']:>8}       {cm['FP']:>8}")
print(f"    Actual 1     {cm['FN']:>8}       {cm['TP']:>8}")
print(f"\n  True Negatives:  {cm['TN']}  (correctly identified non-diabetic)")
print(f"  True Positives:  {cm['TP']}  (correctly identified diabetic)")
print(f"  False Positives: {cm['FP']}  (false alarms — predicted diabetic but wasn't)")
print(f"  False Negatives: {cm['FN']}  (missed cases — was diabetic but we said no)")

# --- ROC-AUC (manual) ---
def compute_roc_auc(y_true, y_proba):
    """
    Compute ROC curve and AUC score manually.
    
    ROC = Receiver Operating Characteristic
    Plots True Positive Rate vs False Positive Rate at various thresholds.
    AUC = Area Under the ROC Curve (1.0 = perfect, 0.5 = random guessing)
    """
    thresholds = np.linspace(0, 1, 200)
    tpr_list, fpr_list = [], []

    for t in thresholds:
        y_pred_t = (y_proba >= t).astype(int)
        TP = np.sum((y_pred_t == 1) & (y_true == 1))
        FP = np.sum((y_pred_t == 1) & (y_true == 0))
        FN = np.sum((y_pred_t == 0) & (y_true == 1))
        TN = np.sum((y_pred_t == 0) & (y_true == 0))

        tpr = TP / (TP + FN) if (TP + FN) > 0 else 0
        fpr = FP / (FP + TN) if (FP + TN) > 0 else 0
        tpr_list.append(tpr)
        fpr_list.append(fpr)

    # AUC using trapezoidal rule
    sorted_idx = np.argsort(fpr_list)
    fpr_sorted = np.array(fpr_list)[sorted_idx]
    tpr_sorted = np.array(tpr_list)[sorted_idx]
    auc = np.trapz(tpr_sorted, fpr_sorted)

    return fpr_sorted, tpr_sorted, auc

fpr, tpr, auc_score = compute_roc_auc(y_test, y_test_proba)
print(f"\n  ROC-AUC Score: {auc_score:.4f}")
print(f"  (1.0 = perfect classifier, 0.5 = random guessing)")

# Plot ROC curve
fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(fpr, tpr, color="#e74c3c", linewidth=2, label=f"Logistic Regression (AUC = {auc_score:.3f})")
ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random (AUC = 0.500)")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve — Diabetes Prediction")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "05_roc_curve.png"), dpi=150)
plt.close()

# Plot confusion matrix
fig, ax = plt.subplots(figsize=(6, 5))
cm_matrix = np.array([[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]])
sns.heatmap(cm_matrix, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Not Diabetic", "Diabetic"],
            yticklabels=["Not Diabetic", "Diabetic"],
            annot_kws={"size": 16})
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix — Test Set")
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "06_confusion_matrix.png"), dpi=150)
plt.close()

# ═══════════════════════════════════════════════════════════════════════════
# PHASE 6: COMPARE WITH SKLEARN
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("  PHASE 6: SKLEARN COMPARISON")
print("=" * 60)

from sklearn.linear_model import LogisticRegression as SklearnLR
from sklearn.metrics import accuracy_score, f1_score

sklearn_model = SklearnLR(max_iter=2000, random_state=42)
sklearn_model.fit(X_train_scaled, y_train)
sklearn_pred = sklearn_model.predict(X_test_scaled)

sklearn_acc = accuracy_score(y_test, sklearn_pred)
sklearn_f1 = f1_score(y_test, sklearn_pred)

print(f"\n  {'Model':<30} {'Accuracy':>10} {'F1 Score':>10}")
print(f"  {'-'*52}")
print(f"  {'Ours (from scratch)':<30} {test_metrics['accuracy']:>10.4f} {test_metrics['f1_score']:>10.4f}")
print(f"  {'Sklearn LogisticRegression':<30} {sklearn_acc:>10.4f} {sklearn_f1:>10.4f}")

diff_acc = abs(test_metrics["accuracy"] - sklearn_acc)
diff_f1 = abs(test_metrics["f1_score"] - sklearn_f1)
print(f"\n  Difference — Accuracy: {diff_acc:.4f}, F1: {diff_f1:.4f}")
if diff_acc < 0.02:
    print("  Our from-scratch implementation is on par with sklearn!")

# ═══════════════════════════════════════════════════════════════════════════
# PHASE 7: SAVE MODEL ARTIFACTS
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("  PHASE 7: SAVING MODEL ARTIFACTS")
print("=" * 60)

model_dir = os.path.join(os.path.dirname(__file__), "model")
os.makedirs(model_dir, exist_ok=True)

# Save model weights and bias
model_params = {
    "weights": model.weights.tolist(),
    "bias": float(model.bias),
    "feature_names": feature_names,
    "train_mean": train_mean.tolist(),
    "train_std": train_std.tolist(),
    "learning_rate": model.learning_rate,
    "n_iterations": model.n_iterations,
    "metrics": {
        "train": {k: float(v) if isinstance(v, (float, np.floating)) else v for k, v in train_metrics.items()},
        "test": {k: float(v) if isinstance(v, (float, np.floating)) else v for k, v in test_metrics.items()},
        "roc_auc": float(auc_score),
    }
}

params_path = os.path.join(model_dir, "model_params.json")
with open(params_path, "w") as f:
    json.dump(model_params, f, indent=2)
print(f"  Model params → {params_path}")

# Also save as joblib for the sklearn model (for comparison)
sklearn_path = os.path.join(model_dir, "sklearn_model.pkl")
joblib.dump(sklearn_model, sklearn_path)
print(f"  Sklearn model → {sklearn_path}")

print(f"\n  Plots saved to:  ../data/plots/")
print(f"  Model saved to:  {model_dir}/")
print(f"\n{'=' * 60}")
print(f"  TRAINING COMPLETE!")
print(f"{'=' * 60}")
