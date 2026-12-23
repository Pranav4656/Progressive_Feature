import os
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS_DIR = "results"

TRAJECTORY_FILE = os.path.join(
    RESULTS_DIR,
    "local_fragility_trajectories.csv"
)

SUMMARY_FILE = os.path.join(
    RESULTS_DIR,
    "local_fragility_summary.csv"
)

HIGH_CONFIDENCE_THRESHOLD = 0.90


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("CONFIDENCE VS PREDICTION FRAGILITY ANALYSIS")
print("=" * 70)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading local fragility trajectories...")

trajectories = pd.read_csv(
    TRAJECTORY_FILE
)

print(
    f"Trajectory records: {len(trajectories):,}"
)

print("\nLoading local fragility summary...")

summary = pd.read_csv(
    SUMMARY_FILE
)

print(
    f"Summary records: {len(summary):,}"
)


# ============================================================
# VALIDATE REQUIRED COLUMNS
# ============================================================

required_summary_columns = [
    "model",
    "sample_index",
    "condition",
    "fragile_regime",
    "original_prediction",
    "original_confidence",
    "mean_FA",
    "FT",
    "prediction_flip_stage",
    "confidence_drop"
]

missing_summary = [
    c for c in required_summary_columns
    if c not in summary.columns
]

if missing_summary:
    raise ValueError(
        "Missing required columns in summary: "
        f"{missing_summary}"
    )

required_trajectory_columns = [
    "model",
    "sample_index",
    "condition",
    "stage",
    "confidence"
]

missing_trajectory = [
    c for c in required_trajectory_columns
    if c not in trajectories.columns
]

if missing_trajectory:
    raise ValueError(
        "Missing required columns in trajectories: "
        f"{missing_trajectory}"
    )


# ============================================================
# CONFIDENCE GROUPS
# ============================================================

def assign_confidence_group(confidence):

    if confidence < 0.60:
        return "<0.60"

    elif confidence < 0.70:
        return "0.60-0.70"

    elif confidence < 0.80:
        return "0.70-0.80"

    elif confidence < 0.90:
        return "0.80-0.90"

    else:
        return "0.90+"


summary["confidence_group"] = (
    summary["original_confidence"]
    .apply(assign_confidence_group)
)


# ============================================================
# OVERALL CONFIDENCE-GROUP SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("OVERALL CONFIDENCE-GROUP SUMMARY")
print("=" * 70)

overall_summary = (
    summary
    .groupby(
        [
            "model",
            "confidence_group"
        ],
        as_index=False
    )
    .agg(
        n=("sample_index", "count"),
        mean_original_confidence=(
            "original_confidence",
            "mean"
        ),
        median_original_confidence=(
            "original_confidence",
            "median"
        ),
        mean_FA=("mean_FA", "mean"),
        median_FA=("mean_FA", "median"),
        std_FA=("mean_FA", "std"),
        mean_FT=("FT", "mean"),
        median_FT=("FT", "median"),
        mean_confidence_drop=(
            "confidence_drop",
            "mean"
        ),
        median_confidence_drop=(
            "confidence_drop",
            "median"
        ),
        flip_rate=(
            "prediction_flip_stage",
            lambda x: np.mean(x <= 12)
        )
    )
)

confidence_order = {
    "<0.60": 0,
    "0.60-0.70": 1,
    "0.70-0.80": 2,
    "0.80-0.90": 3,
    "0.90+": 4
}

overall_summary["sort_order"] = (
    overall_summary["confidence_group"]
    .map(confidence_order)
)

overall_summary = (
    overall_summary
    .sort_values(
        ["model", "sort_order"]
    )
    .drop(columns=["sort_order"])
)

print(
    overall_summary.to_string(
        index=False
    )
)


# ============================================================
# HIGH-CONFIDENCE VS BELOW 0.90
# ============================================================

print("\n" + "=" * 70)
print("HIGH-CONFIDENCE VS NON-HIGH-CONFIDENCE")
print("=" * 70)

summary["high_confidence"] = (
    summary["original_confidence"]
    >= HIGH_CONFIDENCE_THRESHOLD
).astype(int)

summary["confidence_category"] = np.where(
    summary["high_confidence"] == 1,
    "High-confidence",
    "Below 0.90"
)

high_conf_summary = (
    summary
    .groupby(
        [
            "model",
            "confidence_category"
        ],
        as_index=False
    )
    .agg(
        n=("sample_index", "count"),
        mean_confidence=(
            "original_confidence",
            "mean"
        ),
        mean_FA=("mean_FA", "mean"),
        median_FA=("mean_FA", "median"),
        mean_FT=("FT", "mean"),
        median_FT=("FT", "median"),
        mean_confidence_drop=(
            "confidence_drop",
            "mean"
        ),
        median_confidence_drop=(
            "confidence_drop",
            "median"
        ),
        flip_rate=(
            "prediction_flip_stage",
            lambda x: np.mean(x <= 12)
        )
    )
)

print(
    high_conf_summary.to_string(
        index=False
    )
)


# ============================================================
# HIGH-CONFIDENCE BY CONDITION
# ============================================================

print("\n" + "=" * 70)
print("HIGH-CONFIDENCE RESULTS BY CONDITION")
print("=" * 70)

high_conf_condition = (
    summary[
        summary["high_confidence"] == 1
    ]
    .groupby(
        [
            "model",
            "condition"
        ],
        as_index=False
    )
    .agg(
        n=("sample_index", "count"),
        mean_confidence=(
            "original_confidence",
            "mean"
        ),
        mean_FA=("mean_FA", "mean"),
        median_FA=("mean_FA", "median"),
        mean_FT=("FT", "mean"),
        median_FT=("FT", "median"),
        mean_confidence_drop=(
            "confidence_drop",
            "mean"
        ),
        flip_rate=(
            "prediction_flip_stage",
            lambda x: np.mean(x <= 12)
        )
    )
)

print(
    high_conf_condition.to_string(
        index=False
    )
)


# ============================================================
# C4 HIGH-CONFIDENCE REGIME COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("C4 HIGH-CONFIDENCE REGIME COMPARISON")
print("=" * 70)

c4_high = summary[
    (summary["condition"] == "C4") &
    (summary["high_confidence"] == 1)
].copy()

if len(c4_high) > 0:

    c4_high_regime = (
        c4_high
        .groupby(
            [
                "model",
                "fragile_regime"
            ],
            as_index=False
        )
        .agg(
            n=("sample_index", "count"),
            mean_confidence=(
                "original_confidence",
                "mean"
            ),
            mean_FA=("mean_FA", "mean"),
            median_FA=("mean_FA", "median"),
            mean_FT=("FT", "mean"),
            median_FT=("FT", "median"),
            mean_confidence_drop=(
                "confidence_drop",
                "mean"
            ),
            flip_rate=(
                "prediction_flip_stage",
                lambda x: np.mean(x <= 12)
            )
        )
    )

    print(
        c4_high_regime.to_string(
            index=False
        )
    )

else:

    print(
        "No C4 high-confidence samples found."
    )

    c4_high_regime = pd.DataFrame()


# ============================================================
# CONFIDENCE DECILES
# ============================================================

print("\n" + "=" * 70)
print("FA BY CONFIDENCE DECILE")
print("=" * 70)

summary["confidence_decile"] = (
    summary
    .groupby("model")["original_confidence"]
    .transform(
        lambda x: pd.qcut(
            x,
            q=10,
            labels=False,
            duplicates="drop"
        ) + 1
    )
)

decile_summary = (
    summary
    .groupby(
        [
            "model",
            "confidence_decile"
        ],
        as_index=False
    )
    .agg(
        n=("sample_index", "count"),
        mean_confidence=(
            "original_confidence",
            "mean"
        ),
        mean_FA=("mean_FA", "mean"),
        median_FA=("mean_FA", "median"),
        mean_FT=("FT", "mean"),
        mean_confidence_drop=(
            "confidence_drop",
            "mean"
        )
    )
)

print(
    decile_summary.to_string(
        index=False
    )
)


# ============================================================
# CORRELATION ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("CONFIDENCE-FRAGILITY CORRELATION")
print("=" * 70)

correlation_rows = []

for model_name in summary["model"].unique():

    model_data = summary[
        summary["model"] == model_name
    ]

    correlation_rows.append({
        "model": model_name,

        "pearson_confidence_FA":
            model_data["original_confidence"]
            .corr(
                model_data["mean_FA"],
                method="pearson"
            ),

        "spearman_confidence_FA":
            model_data["original_confidence"]
            .corr(
                model_data["mean_FA"],
                method="spearman"
            ),

        "pearson_confidence_FT":
            model_data["original_confidence"]
            .corr(
                model_data["FT"],
                method="pearson"
            ),

        "spearman_confidence_FT":
            model_data["original_confidence"]
            .corr(
                model_data["FT"],
                method="spearman"
            ),

        "pearson_confidence_drop":
            model_data["original_confidence"]
            .corr(
                model_data["confidence_drop"],
                method="pearson"
            ),

        "spearman_confidence_drop":
            model_data["original_confidence"]
            .corr(
                model_data["confidence_drop"],
                method="spearman"
            )
    })

correlation_summary = pd.DataFrame(
    correlation_rows
)

print(
    correlation_summary.to_string(
        index=False
    )
)


# ============================================================
# HIGH-CONFIDENCE TRAJECTORIES
# ============================================================

print("\n" + "=" * 70)
print("PROGRESSIVE CONFIDENCE TRAJECTORY")
print("=" * 70)

high_conf_ids = summary.loc[
    summary["high_confidence"] == 1,
    [
        "model",
        "sample_index"
    ]
]

high_conf_trajectories = trajectories.merge(
    high_conf_ids,
    on=[
        "model",
        "sample_index"
    ],
    how="inner"
)

if len(high_conf_trajectories) > 0:

    high_conf_trajectory_summary = (
        high_conf_trajectories
        .groupby(
            [
                "model",
                "stage"
            ],
            as_index=False
        )
        .agg(
            n=("sample_index", "count"),
            mean_confidence=(
                "confidence",
                "mean"
            ),
            median_confidence=(
                "confidence",
                "median"
            )
        )
    )

    print(
        high_conf_trajectory_summary.to_string(
            index=False
        )
    )

else:

    print(
        "No high-confidence trajectory records found."
    )

    high_conf_trajectory_summary = pd.DataFrame()


# ============================================================
# C4 REGIME TRAJECTORY
# ============================================================

print("\n" + "=" * 70)
print("C4 STABLE VS FRAGILE TRAJECTORY")
print("=" * 70)

# IMPORTANT:
# local_fragility_trajectories already contains fragile_regime.
# Therefore we do NOT merge fragile_regime from summary.
# We only use summary to identify the C4 sample IDs.

c4_ids = summary[
    summary["condition"] == "C4"
][
    [
        "model",
        "sample_index"
    ]
].drop_duplicates()

c4_trajectories = trajectories.merge(
    c4_ids,
    on=[
        "model",
        "sample_index"
    ],
    how="inner"
)

if "fragile_regime" not in c4_trajectories.columns:

    raise ValueError(
        "fragile_regime was not found in "
        "local_fragility_trajectories.csv"
    )

c4_trajectory_summary = (
    c4_trajectories
    .groupby(
        [
            "model",
            "fragile_regime",
            "stage"
        ],
        as_index=False
    )
    .agg(
        n=("sample_index", "count"),
        mean_confidence=(
            "confidence",
            "mean"
        ),
        median_confidence=(
            "confidence",
            "median"
        )
    )
)

print(
    c4_trajectory_summary.to_string(
        index=False
    )
)


# ============================================================
# SAVE RESULTS
# ============================================================

outputs = {
    "confidence_group_fragility_summary.csv":
        overall_summary,

    "high_confidence_vs_other_summary.csv":
        high_conf_summary,

    "high_confidence_by_condition.csv":
        high_conf_condition,

    "high_confidence_C4_regime_summary.csv":
        c4_high_regime,

    "confidence_decile_fragility.csv":
        decile_summary,

    "confidence_fragility_correlations.csv":
        correlation_summary,

    "high_confidence_trajectories.csv":
        high_conf_trajectory_summary,

    "C4_regime_trajectories.csv":
        c4_trajectory_summary
}


print("\n" + "=" * 70)
print("SAVING RESULTS")
print("=" * 70)

for filename, dataframe in outputs.items():

    path = os.path.join(
        RESULTS_DIR,
        filename
    )

    dataframe.to_csv(
        path,
        index=False
    )

    print(
        f"Saved: {path}"
    )


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 70)
print("CONFIDENCE-FRAGILITY ANALYSIS COMPLETE")
print("=" * 70)

print("""
The analysis successfully evaluates:

1. Confidence groups
2. High-confidence vs lower-confidence predictions
3. Confidence deciles
4. Confidence-fragility correlations
5. Progressive confidence trajectories
6. C4 stable vs fragile trajectories

No dataset modification was performed.
No model labels were changed.
No experimental results were manually altered.

Done.
""")