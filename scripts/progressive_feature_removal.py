import os
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


# ============================================================
# SETTINGS
# ============================================================

RANDOM_STATE = 42

FEATURES = [f"x{i:02d}" for i in range(1, 13)]

DATA_FILE = "synthetic_fragility_dataset.csv"
RESULTS_DIR = "results"

BATCH_SIZE = 2000


# ============================================================
# LOAD DATA
# ============================================================

print("Loading dataset...")

df = pd.read_csv(DATA_FILE)

X = df[FEATURES]
y = df["target"]

stratify = (
    df["condition"].astype(str)
    + "_"
    + df["target"].astype(str)
)

Xtr, Xte, ytr, yte, ids_tr, ids_te, c_tr, c_te = train_test_split(
    X,
    y,
    df["sample_id"],
    df["condition"],
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=stratify
)

# Median values are used as the neutral replacement
# when a feature is progressively removed.
medians = Xtr.median()

print(f"Training samples : {len(Xtr)}")
print(f"Test samples     : {len(Xte)}")


# ============================================================
# MODELS
# ============================================================

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=1,
        random_state=RANDOM_STATE
    )
}


# ============================================================
# TRAIN MODELS
# ============================================================

print("\nTraining models...")

for model_name, model in models.items():

    print(f"Training {model_name}...")

    model.fit(Xtr, ytr)

    print(f"{model_name} training complete.")


# ============================================================
# PREPARE TEST DATA
# ============================================================

Xte_np = Xte.to_numpy()

ids = np.asarray(ids_te)
conds = np.asarray(c_te)
targets = np.asarray(yte)


# ============================================================
# RESULT STORAGE
# ============================================================

trajectory_rows = []
summary_rows = []


# ============================================================
# BATCH PREDICTION FUNCTION
# ============================================================

def predict_probability(model, array):

    """
    Predict probability of class 1 for a NumPy array.

    Predictions are performed in batches to avoid excessive
    memory use and repeated joblib overhead.
    """

    probabilities = []

    for start in range(0, len(array), BATCH_SIZE):

        end = min(start + BATCH_SIZE, len(array))

        batch = array[start:end]

        batch_df = pd.DataFrame(
            batch,
            columns=FEATURES
        )

        p = model.predict_proba(batch_df)[:, 1]

        probabilities.extend(p)

    return np.asarray(probabilities)


# ============================================================
# MAIN PROGRESSIVE FEATURE-REMOVAL EXPERIMENT
# ============================================================

for model_name, model in models.items():

    print("\n" + "=" * 70)
    print(f"Running progressive feature removal: {model_name}")
    print("=" * 70)

    # --------------------------------------------------------
    # GLOBAL FEATURE IMPORTANCE
    # --------------------------------------------------------

    importance_values = model.feature_importances_

    order_idx = np.argsort(importance_values)[::-1]

    removal_order = [
        FEATURES[i]
        for i in order_idx
    ]

    print("\nFeature removal order:")

    for rank, feature_index in enumerate(order_idx, start=1):

        feature = FEATURES[feature_index]

        print(
            f"{rank:2d}. {feature:<5} "
            f"importance = {importance_values[feature_index]:.6f}"
        )

    # --------------------------------------------------------
    # ORIGINAL PREDICTIONS
    # --------------------------------------------------------

    print("\nCalculating original predictions...")

    original_p = predict_probability(
        model,
        Xte_np
    )

    original_conf = np.maximum(
        original_p,
        1 - original_p
    )

    original_pred = (original_p >= 0.5).astype(int)

    # --------------------------------------------------------
    # PROCESS TEST DATA IN SAMPLE BATCHES
    # --------------------------------------------------------

    total_samples = len(Xte_np)

    for batch_start in range(
        0,
        total_samples,
        BATCH_SIZE
    ):

        batch_end = min(
            batch_start + BATCH_SIZE,
            total_samples
        )

        print(
            f"\rProcessing samples "
            f"{batch_start + 1:,}-{batch_end:,} "
            f"of {total_samples:,}...",
            end=""
        )

        batch_original = Xte_np[
            batch_start:batch_end
        ]

        batch_ids = ids[
            batch_start:batch_end
        ]

        batch_conditions = conds[
            batch_start:batch_end
        ]

        batch_targets = targets[
            batch_start:batch_end
        ]

        batch_original_p = original_p[
            batch_start:batch_end
        ]

        batch_original_conf = original_conf[
            batch_start:batch_end
        ]

        batch_original_pred = original_pred[
            batch_start:batch_end
        ]

        batch_size_actual = len(batch_original)

        # ----------------------------------------------------
        # CREATE ALL PROGRESSIVE STAGES
        # ----------------------------------------------------
        #
        # Shape:
        #
        #     samples × stages × features
        #
        # Stage 0 = original data
        # Stage 1 = remove most important feature
        # Stage 2 = remove top 2 features
        # ...
        # Stage 12 = remove all features
        #
        # ----------------------------------------------------

        stage_arrays = []

        for stage in range(13):

            stage_data = batch_original.copy()

            if stage > 0:

                for feature in removal_order[:stage]:

                    feature_index = FEATURES.index(feature)

                    stage_data[:, feature_index] = medians[
                        feature
                    ]

            stage_arrays.append(stage_data)

        # ----------------------------------------------------
        # COMBINE ALL STAGES INTO ONE BATCH
        # ----------------------------------------------------

        combined_data = np.concatenate(
            stage_arrays,
            axis=0
        )

        # ----------------------------------------------------
        # PREDICT ALL STAGES AT ONCE
        # ----------------------------------------------------

        combined_probabilities = predict_probability(
            model,
            combined_data
        )

        # Reshape:
        #
        # stages × samples
        #
        stage_probabilities = combined_probabilities.reshape(
            13,
            batch_size_actual
        )

        # ----------------------------------------------------
        # STORE TRAJECTORIES
        # ----------------------------------------------------

        for local_index in range(
            batch_size_actual
        ):

            sample_id = batch_ids[local_index]

            condition = batch_conditions[
                local_index
            ]

            target = batch_targets[
                local_index
            ]

            base_confidence = batch_original_conf[
                local_index
            ]

            base_prediction = batch_original_pred[
                local_index
            ]

            sample_probabilities = (
                stage_probabilities[:, local_index]
            )

            sample_confidences = np.maximum(
                sample_probabilities,
                1 - sample_probabilities
            )

            sample_predictions = (
                sample_probabilities >= 0.5
            ).astype(int)

            # ------------------------------------------------
            # TRAJECTORY
            # ------------------------------------------------

            for stage in range(13):

                probability = float(
                    sample_probabilities[stage]
                )

                confidence = float(
                    sample_confidences[stage]
                )

                prediction = int(
                    sample_predictions[stage]
                )

                removed_feature = (
                    removal_order[stage - 1]
                    if stage > 0
                    else ""
                )

                trajectory_rows.append(
                    {
                        "sample_id": sample_id,
                        "condition": condition,
                        "target": target,
                        "model": model_name,
                        "removal_stage": stage,
                        "removed_feature": removed_feature,
                        "probability": probability,
                        "confidence": confidence,
                        "prediction": prediction
                    }
                )

            # ------------------------------------------------
            # FRAGILITY AREA
            # ------------------------------------------------
            #
            # Confidence loss is measured relative to the
            # original prediction.
            #
            # Negative losses are clipped to zero.
            #
            # ------------------------------------------------

            losses = np.maximum(
                0,
                base_confidence
                - sample_confidences[1:]
            )

            fragility_area = float(
                np.mean(losses)
            )

            # ------------------------------------------------
            # FRAGILITY THRESHOLD
            # ------------------------------------------------
            #
            # Current experimental definition:
            #
            # First stage at which confidence falls below
            # 0.90.
            #
            # 13 means the threshold was not reached.
            #
            # ------------------------------------------------

            threshold_candidates = np.where(
                sample_confidences[1:] < 0.90
            )[0]

            if len(threshold_candidates) > 0:

                fragility_threshold = int(
                    threshold_candidates[0] + 1
                )

            else:

                fragility_threshold = 13

            # ------------------------------------------------
            # PREDICTION FLIP
            # ------------------------------------------------

            flip_candidates = np.where(
                sample_predictions[1:]
                != base_prediction
            )[0]

            if len(flip_candidates) > 0:

                prediction_flip_stage = int(
                    flip_candidates[0] + 1
                )

            else:

                prediction_flip_stage = 13

            # ------------------------------------------------
            # SUMMARY
            # ------------------------------------------------

            summary_rows.append(
                {
                    "sample_id": sample_id,
                    "condition": condition,
                    "target": target,
                    "model": model_name,
                    "original_probability": float(
                        sample_probabilities[0]
                    ),
                    "original_confidence": float(
                        sample_confidences[0]
                    ),
                    "final_confidence": float(
                        sample_confidences[-1]
                    ),
                    "confidence_drop": float(
                        sample_confidences[0]
                        - sample_confidences[-1]
                    ),
                    "fragility_area": fragility_area,
                    "fragility_threshold": fragility_threshold,
                    "prediction_flip_stage": prediction_flip_stage
                }
            )

    print("\n")


# ============================================================
# SAVE RESULTS
# ============================================================

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)


# ------------------------------------------------------------
# 1. COMPLETE TRAJECTORIES
# ------------------------------------------------------------

trajectory_df = pd.DataFrame(
    trajectory_rows
)

trajectory_path = os.path.join(
    RESULTS_DIR,
    "progressive_feature_trajectories.csv"
)

trajectory_df.to_csv(
    trajectory_path,
    index=False
)


# ------------------------------------------------------------
# 2. SAMPLE-LEVEL FRAGILITY SUMMARY
# ------------------------------------------------------------

summary_df = pd.DataFrame(
    summary_rows
)

summary_path = os.path.join(
    RESULTS_DIR,
    "fragility_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)


# ------------------------------------------------------------
# 3. CONDITION-LEVEL SUMMARY
# ------------------------------------------------------------

condition_summary = (
    summary_df
    .groupby(
        ["model", "condition"]
    )
    .agg(
        n=("sample_id", "size"),

        mean_FA=(
            "fragility_area",
            "mean"
        ),

        median_FA=(
            "fragility_area",
            "median"
        ),

        mean_FT=(
            "fragility_threshold",
            "mean"
        ),

        median_FT=(
            "fragility_threshold",
            "median"
        ),

        mean_confidence_drop=(
            "confidence_drop",
            "mean"
        ),

        flip_rate=(
            "prediction_flip_stage",
            lambda s: np.mean(s < 13)
        )
    )
    .reset_index()
)

condition_path = os.path.join(
    RESULTS_DIR,
    "fragility_by_condition.csv"
)

condition_summary.to_csv(
    condition_path,
    index=False
)


# ============================================================
# DISPLAY SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PROGRESSIVE FEATURE-REMOVAL EXPERIMENT COMPLETE")
print("=" * 70)

print("\nCondition-level results:\n")

print(
    condition_summary.to_string(
        index=False
    )
)

print("\nSaved files:")

print(
    f"  {trajectory_path}"
)

print(
    f"  {summary_path}"
)

print(
    f"  {condition_path}"
)

print("\nDone.")