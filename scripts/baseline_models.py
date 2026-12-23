import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from xgboost import XGBClassifier


# ============================================================
# CONFIGURATION
# ============================================================

DATA_FILE = "synthetic_fragility_dataset.csv"
RESULTS_DIR = "results"

FEATURES = [
    "x01", "x02", "x03", "x04",
    "x05", "x06", "x07", "x08",
    "x09", "x10", "x11", "x12"
]

TARGET = "target"

RANDOM_STATE = 42

# 80:20 train-test split
TEST_SIZE = 0.20


# ============================================================
# CREATE RESULTS DIRECTORY
# ============================================================

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 70)
print("BASELINE MODEL TRAINING")
print("=" * 70)

print("\nLoading dataset...")

df = pd.read_csv(DATA_FILE)

print(f"Dataset shape: {df.shape}")

# ------------------------------------------------------------
# Validate expected dataset
# ------------------------------------------------------------

expected_rows = 200000

if len(df) != expected_rows:
    raise ValueError(
        f"Expected {expected_rows:,} rows, found {len(df):,}"
    )

expected_conditions = {"C1", "C2", "C3", "C4"}

actual_conditions = set(df["condition"].unique())

if actual_conditions != expected_conditions:
    raise ValueError(
        f"Expected conditions {expected_conditions}, "
        f"found {actual_conditions}"
    )

for condition in sorted(expected_conditions):
    count = (df["condition"] == condition).sum()

    if count != 50000:
        raise ValueError(
            f"Expected 50,000 rows for {condition}, found {count:,}"
        )

print("\nDataset validation passed.")

print("\nCondition counts:")
print(df["condition"].value_counts().sort_index())


# ============================================================
# PREPARE FEATURES
# ============================================================

print("\n" + "=" * 70)
print("FEATURE PREPARATION")
print("=" * 70)

# IMPORTANT:
# fragile_regime is metadata only.
# condition and sample_id are also NOT model features.

X = df[FEATURES].copy()
y = df[TARGET].copy()

print(f"\nNumber of model features: {len(FEATURES)}")
print(f"Training samples before split: {len(X):,}")

print("\nFeatures used:")
print(FEATURES)

print("\nMetadata excluded from model:")
print([
    "sample_id",
    "condition",
    "fragile_regime"
])


# ============================================================
# TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\n" + "=" * 70)
print("TRAIN-TEST SPLIT")
print("=" * 70)

print(f"\nTraining samples: {len(X_train):,}")
print(f"Testing samples:  {len(X_test):,}")

print(
    f"Training target positive rate: "
    f"{y_train.mean():.4f}"
)

print(
    f"Testing target positive rate:  "
    f"{y_test.mean():.4f}"
)


# ============================================================
# RANDOM FOREST
# ============================================================

print("\n" + "=" * 70)
print("RANDOM FOREST")
print("=" * 70)

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

print("\nTraining Random Forest...")

rf.fit(X_train, y_train)

print("Random Forest training complete.")


# Predictions
rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]

rf_accuracy = accuracy_score(y_test, rf_pred)
rf_precision = precision_score(y_test, rf_pred, zero_division=0)
rf_recall = recall_score(y_test, rf_pred, zero_division=0)
rf_f1 = f1_score(y_test, rf_pred, zero_division=0)
rf_auc = roc_auc_score(y_test, rf_prob)

rf_confidence = rf.predict_proba(X_test).max(axis=1)

rf_mean_confidence = rf_confidence.mean()

rf_high_confidence_rate = (
    rf_confidence >= 0.90
).mean()


print("\nRandom Forest Results:")
print(f"Accuracy:             {rf_accuracy:.6f}")
print(f"Precision:            {rf_precision:.6f}")
print(f"Recall:               {rf_recall:.6f}")
print(f"F1 Score:             {rf_f1:.6f}")
print(f"ROC-AUC:              {rf_auc:.6f}")
print(f"Mean Confidence:      {rf_mean_confidence:.6f}")
print(
    f"High Confidence Rate: {rf_high_confidence_rate:.6f}"
)


# Feature importance
rf_importance = pd.DataFrame({
    "feature": FEATURES,
    "importance": rf.feature_importances_
}).sort_values(
    "importance",
    ascending=False
)

print("\nRandom Forest Feature Importance:")
print(rf_importance.to_string(index=False))


# Save RF model
rf_model_path = os.path.join(
    RESULTS_DIR,
    "random_forest_baseline.joblib"
)

joblib.dump(rf, rf_model_path)

print(f"\nRandom Forest model saved to:")
print(rf_model_path)


# ============================================================
# XGBOOST
# ============================================================

print("\n" + "=" * 70)
print("XGBOOST")
print("=" * 70)

xgb = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

print("\nTraining XGBoost...")

xgb.fit(X_train, y_train)

print("XGBoost training complete.")


# Predictions
xgb_pred = xgb.predict(X_test)
xgb_prob = xgb.predict_proba(X_test)[:, 1]

xgb_accuracy = accuracy_score(y_test, xgb_pred)
xgb_precision = precision_score(y_test, xgb_pred, zero_division=0)
xgb_recall = recall_score(y_test, xgb_pred, zero_division=0)
xgb_f1 = f1_score(y_test, xgb_pred, zero_division=0)
xgb_auc = roc_auc_score(y_test, xgb_prob)

xgb_confidence = xgb.predict_proba(X_test).max(axis=1)

xgb_mean_confidence = xgb_confidence.mean()

xgb_high_confidence_rate = (
    xgb_confidence >= 0.90
).mean()


print("\nXGBoost Results:")
print(f"Accuracy:             {xgb_accuracy:.6f}")
print(f"Precision:            {xgb_precision:.6f}")
print(f"Recall:               {xgb_recall:.6f}")
print(f"F1 Score:             {xgb_f1:.6f}")
print(f"ROC-AUC:              {xgb_auc:.6f}")
print(f"Mean Confidence:      {xgb_mean_confidence:.6f}")
print(
    f"High Confidence Rate: {xgb_high_confidence_rate:.6f}"
)


# Feature importance
xgb_importance = pd.DataFrame({
    "feature": FEATURES,
    "importance": xgb.feature_importances_
}).sort_values(
    "importance",
    ascending=False
)

print("\nXGBoost Feature Importance:")
print(xgb_importance.to_string(index=False))


# Save XGB model
xgb_model_path = os.path.join(
    RESULTS_DIR,
    "xgboost_baseline.joblib"
)

joblib.dump(xgb, xgb_model_path)

print(f"\nXGBoost model saved to:")
print(xgb_model_path)


# ============================================================
# COMBINED RESULTS TABLE
# ============================================================

results = pd.DataFrame([
    {
        "model": "Random Forest",
        "accuracy": rf_accuracy,
        "precision": rf_precision,
        "recall": rf_recall,
        "f1": rf_f1,
        "roc_auc": rf_auc,
        "mean_confidence": rf_mean_confidence,
        "high_confidence_rate": rf_high_confidence_rate
    },
    {
        "model": "XGBoost",
        "accuracy": xgb_accuracy,
        "precision": xgb_precision,
        "recall": xgb_recall,
        "f1": xgb_f1,
        "roc_auc": xgb_auc,
        "mean_confidence": xgb_mean_confidence,
        "high_confidence_rate": xgb_high_confidence_rate
    }
])

results_path = os.path.join(
    RESULTS_DIR,
    "baseline_model_results.csv"
)

results.to_csv(
    results_path,
    index=False
)


# ============================================================
# SAVE FEATURE IMPORTANCE
# ============================================================

feature_importance = pd.DataFrame({
    "feature": FEATURES,
    "random_forest_importance": rf.feature_importances_,
    "xgboost_importance": xgb.feature_importances_
})

feature_importance = feature_importance.sort_values(
    "random_forest_importance",
    ascending=False
)

importance_path = os.path.join(
    RESULTS_DIR,
    "baseline_feature_importance.csv"
)

feature_importance.to_csv(
    importance_path,
    index=False
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("BASELINE TRAINING COMPLETE")
print("=" * 70)

print("\nResults saved:")
print(f"- {results_path}")
print(f"- {importance_path}")
print(f"- {rf_model_path}")
print(f"- {xgb_model_path}")

print("\nBaseline comparison:")
print(results.to_string(index=False))

print("\nNext step:")
print("Use the corrected baseline models for the")
print("progressive feature-removal experiment.")