import os
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


# ============================================================
# CONFIGURATION
# ============================================================

DATA_FILE = "synthetic_fragility_dataset.csv"
RESULTS_DIR = "results"

RANDOM_STATE = 42
SAMPLE_PER_REGIME = 1000

FEATURES = [
    "x01", "x02", "x03", "x04",
    "x05", "x06", "x07", "x08",
    "x09", "x10", "x11", "x12"
]

SHORTCUT_FEATURES = ["x01", "x02"]

BACKGROUND_FEATURES = [
    "x03", "x04", "x05",
    "x06", "x07", "x08"
]


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("C4 GROUP REMOVAL DIAGNOSTIC")
print("=" * 70)

print("\nLoading dataset...")

df = pd.read_csv(DATA_FILE)

print(f"Dataset shape: {df.shape}")

X = df[FEATURES].copy()
y = df["target"].copy()


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)


# ============================================================
# TRAIN MODELS
# ============================================================

print("\n" + "=" * 70)
print("TRAINING MODELS")
print("=" * 70)

print("\nTraining Random Forest...")

rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

rf.fit(X_train, y_train)

print("Random Forest trained.")

print("\nTraining XGBoost...")

xgb = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=RANDOM_STATE,
    eval_metric="logloss",
    n_jobs=-1
)

xgb.fit(X_train, y_train)

print("XGBoost trained.")


# ============================================================
# SELECT C4 TEST SAMPLES
# ============================================================

print("\n" + "=" * 70)
print("SELECTING C4 SAMPLES")
print("=" * 70)

# Use original dataframe indices so fragile_regime can be recovered.
c4_test_indices = X_test.index[
    df.loc[X_test.index, "condition"] == "C4"
]

c4_test = df.loc[
    c4_test_indices
].copy()

print(
    f"C4 test samples available: "
    f"{len(c4_test):,}"
)

stable_pool = c4_test[
    c4_test["fragile_regime"] == 0
]

fragile_pool = c4_test[
    c4_test["fragile_regime"] == 1
]

stable = stable_pool.sample(
    n=min(
        SAMPLE_PER_REGIME,
        len(stable_pool)
    ),
    random_state=RANDOM_STATE
)

fragile = fragile_pool.sample(
    n=min(
        SAMPLE_PER_REGIME,
        len(fragile_pool)
    ),
    random_state=RANDOM_STATE
)

analysis_df = pd.concat(
    [stable, fragile]
).copy()

print(
    f"Stable C4 samples selected: "
    f"{len(stable):,}"
)

print(
    f"Fragile C4 samples selected: "
    f"{len(fragile):,}"
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_probability(model, data):
    return model.predict_proba(
        data[FEATURES]
    )[:, 1]


def confidence_from_probability(probability):
    return np.maximum(
        probability,
        1.0 - probability
    )


# ============================================================
# TRAINING MEDIANS
# ============================================================

# Convert to scalar values explicitly.
# This avoids pandas alignment/indexing problems.
train_medians = X_train[
    FEATURES
].median()

shortcut_medians = {
    feature: float(
        train_medians[feature]
    )
    for feature in SHORTCUT_FEATURES
}

background_medians = {
    feature: float(
        train_medians[feature]
    )
    for feature in BACKGROUND_FEATURES
}


# ============================================================
# RUN GROUP REMOVAL
# ============================================================

results = []

models = {
    "Random Forest": rf,
    "XGBoost": xgb
}

for model_name, model in models.items():

    print("\n" + "=" * 70)
    print(f"MODEL: {model_name}")
    print("=" * 70)

    original_X = analysis_df[
        FEATURES
    ].copy()

    original_prob = get_probability(
        model,
        original_X
    )

    original_conf = confidence_from_probability(
        original_prob
    )

    original_pred = (
        original_prob >= 0.5
    ).astype(int)

    # --------------------------------------------------------
    # ORIGINAL PREDICTION
    # --------------------------------------------------------

    for position, idx in enumerate(
        analysis_df.index
    ):

        results.append({
            "model": model_name,
            "sample_index": idx,
            "condition": analysis_df.loc[
                idx, "condition"
            ],
            "fragile_regime": int(
                analysis_df.loc[
                    idx,
                    "fragile_regime"
                ]
            ),
            "stage": 0,
            "removed_group": "none",
            "removed_features": "",
            "probability": original_prob[position],
            "confidence": original_conf[position],
            "prediction": original_pred[position],
            "confidence_drop": 0.0,
            "prediction_changed": 0
        })

    # --------------------------------------------------------
    # REMOVE X1 + X2 TOGETHER
    # --------------------------------------------------------

    masked_X12 = original_X.copy()

    for feature, value in shortcut_medians.items():
        masked_X12.loc[:, feature] = value

    masked_prob = get_probability(
        model,
        masked_X12
    )

    masked_conf = confidence_from_probability(
        masked_prob
    )

    masked_pred = (
        masked_prob >= 0.5
    ).astype(int)

    for position, idx in enumerate(
        analysis_df.index
    ):

        results.append({
            "model": model_name,
            "sample_index": idx,
            "condition": analysis_df.loc[
                idx, "condition"
            ],
            "fragile_regime": int(
                analysis_df.loc[
                    idx,
                    "fragile_regime"
                ]
            ),
            "stage": 1,
            "removed_group": "shortcut",
            "removed_features": "x01,x02",
            "probability": masked_prob[position],
            "confidence": masked_conf[position],
            "prediction": masked_pred[position],
            "confidence_drop": (
                original_conf[position]
                - masked_conf[position]
            ),
            "prediction_changed": int(
                original_pred[position]
                != masked_pred[position]
            )
        })

    # --------------------------------------------------------
    # REMOVE X3-X8 TOGETHER
    # --------------------------------------------------------

    masked_X38 = original_X.copy()

    for feature, value in background_medians.items():
        masked_X38.loc[:, feature] = value

    masked_prob_38 = get_probability(
        model,
        masked_X38
    )

    masked_conf_38 = confidence_from_probability(
        masked_prob_38
    )

    masked_pred_38 = (
        masked_prob_38 >= 0.5
    ).astype(int)

    for position, idx in enumerate(
        analysis_df.index
    ):

        results.append({
            "model": model_name,
            "sample_index": idx,
            "condition": analysis_df.loc[
                idx, "condition"
            ],
            "fragile_regime": int(
                analysis_df.loc[
                    idx,
                    "fragile_regime"
                ]
            ),
            "stage": 1,
            "removed_group": "background",
            "removed_features": (
                "x03,x04,x05,x06,x07,x08"
            ),
            "probability": masked_prob_38[position],
            "confidence": masked_conf_38[position],
            "prediction": masked_pred_38[position],
            "confidence_drop": (
                original_conf[position]
                - masked_conf_38[position]
            ),
            "prediction_changed": int(
                original_pred[position]
                != masked_pred_38[position]
            )
        })


# ============================================================
# CREATE RESULT DATAFRAME
# ============================================================

results_df = pd.DataFrame(results)


# ============================================================
# GROUP REMOVAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("GROUP REMOVAL RESULTS")
print("=" * 70)

group_summary = (
    results_df[
        results_df["removed_group"] != "none"
    ]
    .groupby(
        [
            "model",
            "fragile_regime",
            "removed_group"
        ],
        as_index=False
    )
    .agg(
        n=(
            "sample_index",
            "nunique"
        ),
        mean_confidence_drop=(
            "confidence_drop",
            "mean"
        ),
        median_confidence_drop=(
            "confidence_drop",
            "median"
        ),
        mean_prediction_changed=(
            "prediction_changed",
            "mean"
        ),
        prediction_change_count=(
            "prediction_changed",
            "sum"
        )
    )
)

group_summary[
    "prediction_change_rate"
] = group_summary[
    "mean_prediction_changed"
]

print(
    group_summary.to_string(
        index=False
    )
)


# ============================================================
# DIRECT X1/X2 COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("DIRECT X1/X2 COMPARISON")
print("=" * 70)

shortcut_summary = group_summary[
    group_summary["removed_group"] == "shortcut"
].copy()

for model_name in shortcut_summary[
    "model"
].unique():

    model_data = shortcut_summary[
        shortcut_summary["model"] == model_name
    ]

    print(
        f"\n{model_name}"
    )

    for regime in [0, 1]:

        row = model_data[
            model_data["fragile_regime"] == regime
        ]

        if len(row) == 0:
            continue

        row = row.iloc[0]

        regime_name = (
            "Stable"
            if regime == 0
            else "Fragile"
        )

        print(
            f"{regime_name}: "
            f"mean confidence drop = "
            f"{row['mean_confidence_drop']:.6f}, "
            f"prediction-change rate = "
            f"{row['prediction_change_rate']:.4f}"
        )


# ============================================================
# ORIGINAL CONFIDENCE BY REGIME
# ============================================================

print("\n" + "=" * 70)
print("ORIGINAL CONFIDENCE BY C4 REGIME")
print("=" * 70)

confidence_summary = (
    results_df[
        results_df["stage"] == 0
    ]
    .groupby(
        [
            "model",
            "fragile_regime"
        ],
        as_index=False
    )
    .agg(
        n=(
            "confidence",
            "count"
        ),
        mean_confidence=(
            "confidence",
            "mean"
        ),
        median_confidence=(
            "confidence",
            "median"
        ),
        std_confidence=(
            "confidence",
            "std"
        ),
        high_confidence_rate=(
            "confidence",
            lambda x: np.mean(
                x >= 0.90
            )
        )
    )
)

print(
    confidence_summary.to_string(
        index=False
    )
)


# ============================================================
# ADDITIONAL DIRECT COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("SHORTCUT VS BACKGROUND COMPARISON")
print("=" * 70)

comparison = (
    group_summary
    .pivot_table(
        index=[
            "model",
            "fragile_regime"
        ],
        columns="removed_group",
        values=[
            "mean_confidence_drop",
            "prediction_change_rate"
        ]
    )
    .reset_index()
)

print(
    comparison.to_string(
        index=False
    )
)


# ============================================================
# SAVE RESULTS
# ============================================================

results_path = os.path.join(
    RESULTS_DIR,
    "diagnostic_group_removal_trajectories.csv"
)

summary_path = os.path.join(
    RESULTS_DIR,
    "diagnostic_group_removal_summary.csv"
)

confidence_path = os.path.join(
    RESULTS_DIR,
    "diagnostic_C4_confidence_by_regime.csv"
)

comparison_path = os.path.join(
    RESULTS_DIR,
    "diagnostic_C4_shortcut_background_comparison.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

group_summary.to_csv(
    summary_path,
    index=False
)

confidence_summary.to_csv(
    confidence_path,
    index=False
)

comparison.to_csv(
    comparison_path,
    index=False
)


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n" + "=" * 70)
print("GROUP REMOVAL DIAGNOSTIC COMPLETE")
print("=" * 70)

print("""
This experiment compares:

1. Joint removal of X1 + X2
   -> intended shortcut information

2. Joint removal of X3-X8
   -> intended distributed/background information

The key question is whether X1 + X2 removal produces
greater confidence degradation and prediction changes
for C4 fragile samples than for C4 stable samples.

Do NOT modify the dataset yet.
""")

print("\nSaved:")
print(f"  {results_path}")
print(f"  {summary_path}")
print(f"  {confidence_path}")
print(f"  {comparison_path}")

print("\nDone.")