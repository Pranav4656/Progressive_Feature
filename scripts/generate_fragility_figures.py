import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS_DIR = "results"

LOCAL_SUMMARY = os.path.join(
    RESULTS_DIR,
    "local_fragility_summary.csv"
)

CONFIDENCE_GROUPS = os.path.join(
    RESULTS_DIR,
    "confidence_group_fragility_summary.csv"
)

CONFIDENCE_DECILES = os.path.join(
    RESULTS_DIR,
    "confidence_decile_fragility.csv"
)

HIGH_CONF_TRAJECTORY = os.path.join(
    RESULTS_DIR,
    "high_confidence_trajectories.csv"
)

C4_TRAJECTORY = os.path.join(
    RESULTS_DIR,
    "C4_regime_trajectories.csv"
)

FIGURE_DIR = os.path.join(
    RESULTS_DIR,
    "figures"
)

os.makedirs(
    FIGURE_DIR,
    exist_ok=True
)


# ============================================================
# GLOBAL PLOT SETTINGS
# ============================================================

plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.size"] = 11


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("GENERATING RESEARCH FIGURES")
print("=" * 70)

print("\nLoading result files...")

summary = pd.read_csv(
    LOCAL_SUMMARY
)

confidence_groups = pd.read_csv(
    CONFIDENCE_GROUPS
)

confidence_deciles = pd.read_csv(
    CONFIDENCE_DECILES
)

high_conf_trajectory = pd.read_csv(
    HIGH_CONF_TRAJECTORY
)

c4_trajectory = pd.read_csv(
    C4_TRAJECTORY
)

print(
    f"Local summary records: {len(summary):,}"
)

print(
    f"Confidence-group records: "
    f"{len(confidence_groups):,}"
)

print(
    f"Confidence-decile records: "
    f"{len(confidence_deciles):,}"
)

print(
    f"High-confidence trajectory records: "
    f"{len(high_conf_trajectory):,}"
)

print(
    f"C4 trajectory records: "
    f"{len(c4_trajectory):,}"
)


# ============================================================
# HELPER
# ============================================================

def save_figure(
    filename
):
    path = os.path.join(
        FIGURE_DIR,
        filename
    )

    plt.tight_layout()

    plt.savefig(
        path,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Saved: {path}"
    )


# ============================================================
# FIGURE 1
# CONFIDENCE VS FRAGILITY AREA
# ============================================================

print(
    "\n[1/5] Creating confidence vs FA figure..."
)

fig = plt.figure(
    figsize=(8, 6)
)

for model in [
    "Random Forest",
    "XGBoost"
]:

    model_df = summary[
        summary["model"] == model
    ]

    plt.scatter(
        model_df["original_confidence"],
        model_df["mean_FA"],
        alpha=0.20,
        s=14,
        label=model
    )

    # Linear trend line
    x = model_df[
        "original_confidence"
    ].to_numpy()

    y = model_df[
        "mean_FA"
    ].to_numpy()

    coefficients = np.polyfit(
        x,
        y,
        1
    )

    trend_x = np.linspace(
        x.min(),
        x.max(),
        100
    )

    trend_y = (
        coefficients[0] * trend_x
        +
        coefficients[1]
    )

    plt.plot(
        trend_x,
        trend_y,
        linewidth=2
    )


plt.xlabel(
    "Original Prediction Confidence"
)

plt.ylabel(
    "Fragility Area (FA)"
)

plt.title(
    "Prediction Confidence vs Fragility Area"
)

plt.legend()

plt.grid(
    alpha=0.25
)

save_figure(
    "Figure_1_Confidence_vs_FA.png"
)


# ============================================================
# FIGURE 2
# HIGH CONFIDENCE VS BELOW 0.90
# ============================================================

print(
    "\n[2/5] Creating confidence-group comparison..."
)

fig = plt.figure(
    figsize=(8, 6)
)

models = [
    "Random Forest",
    "XGBoost"
]

groups = [
    "Below 0.90",
    "High-confidence"
]

x_positions = np.arange(
    len(models)
)

width = 0.35

for i, group in enumerate(groups):

    values = []

    for model in models:

        row = confidence_groups[
            (
                confidence_groups["model"]
                == model
            )
            &
            (
                confidence_groups[
                    "confidence_group"
                ]
                == group
            )
        ]

        if len(row) == 0:
            values.append(np.nan)
        else:
            values.append(
                row.iloc[0]["mean_FA"]
            )

    offset = (
        -width / 2
        if i == 0
        else width / 2
    )

    plt.bar(
        x_positions + offset,
        values,
        width=width,
        label=group
    )


plt.xticks(
    x_positions,
    models
)

plt.ylabel(
    "Mean Fragility Area (FA)"
)

plt.xlabel(
    "Model"
)

plt.title(
    "Fragility Area by Prediction-Confidence Group"
)

plt.legend()

plt.grid(
    axis="y",
    alpha=0.25
)

save_figure(
    "Figure_2_FA_by_Confidence_Group.png"
)


# ============================================================
# FIGURE 3
# CONFIDENCE DECILE VS FA
# ============================================================

print(
    "\n[3/5] Creating confidence-decile figure..."
)

fig = plt.figure(
    figsize=(8, 6)
)

for model in models:

    model_df = confidence_deciles[
        confidence_deciles["model"]
        == model
    ].copy()

    # Sort by decile if available
    if "confidence_decile" in model_df.columns:

        model_df = model_df.sort_values(
            "confidence_decile"
        )

        x = model_df[
            "confidence_decile"
        ]

    elif "decile" in model_df.columns:

        model_df = model_df.sort_values(
            "decile"
        )

        x = model_df[
            "decile"
        ]

    else:

        x = np.arange(
            1,
            len(model_df) + 1
        )

    plt.plot(
        x,
        model_df["mean_FA"],
        marker="o",
        linewidth=2,
        label=model
    )


plt.xlabel(
    "Prediction-Confidence Decile"
)

plt.ylabel(
    "Mean Fragility Area (FA)"
)

plt.title(
    "Fragility Area Across Prediction-Confidence Deciles"
)

plt.legend()

plt.grid(
    alpha=0.25
)

save_figure(
    "Figure_3_FA_by_Confidence_Decile.png"
)


# ============================================================
# FIGURE 4
# HIGH-CONFIDENCE PROGRESSIVE TRAJECTORY
# ============================================================

print(
    "\n[4/5] Creating high-confidence trajectory..."
)

fig = plt.figure(
    figsize=(8, 6)
)

for model in models:

    model_df = high_conf_trajectory[
        high_conf_trajectory["model"]
        == model
    ].copy()

    # Detect stage column
    if "stage" in model_df.columns:
        stage_column = "stage"

    elif "removal_stage" in model_df.columns:
        stage_column = "removal_stage"

    else:
        raise ValueError(
            "Could not find stage column "
            "in high-confidence trajectory file."
        )

    # Detect confidence column
    if "mean_confidence" in model_df.columns:
        confidence_column = "mean_confidence"

    elif "confidence" in model_df.columns:
        confidence_column = "confidence"

    else:
        raise ValueError(
            "Could not find confidence column "
            "in high-confidence trajectory file."
        )

    model_df = model_df.sort_values(
        stage_column
    )

    plt.plot(
        model_df[stage_column],
        model_df[confidence_column],
        marker="o",
        linewidth=2,
        label=model
    )


plt.xlabel(
    "Progressive Feature-Removal Stage"
)

plt.ylabel(
    "Mean Prediction Confidence"
)

plt.title(
    "Confidence Degradation of High-Confidence Predictions"
)

plt.xticks(
    range(0, 13)
)

plt.legend()

plt.grid(
    alpha=0.25
)

save_figure(
    "Figure_4_High_Confidence_Trajectory.png"
)


# ============================================================
# FIGURE 5
# C4 STABLE VS FRAGILE REGIME
# ============================================================

print(
    "\n[5/5] Creating C4 regime trajectory..."
)

fig = plt.figure(
    figsize=(8, 6)
)

for model in models:

    model_df = c4_trajectory[
        c4_trajectory["model"]
        == model
    ].copy()

    if "stage" in model_df.columns:
        stage_column = "stage"

    elif "removal_stage" in model_df.columns:
        stage_column = "removal_stage"

    else:
        raise ValueError(
            "Could not find stage column "
            "in C4 trajectory file."
        )

    if "mean_confidence" in model_df.columns:
        confidence_column = "mean_confidence"

    elif "confidence" in model_df.columns:
        confidence_column = "confidence"

    else:
        raise ValueError(
            "Could not find confidence column "
            "in C4 trajectory file."
        )

    if "fragile_regime" not in model_df.columns:

        raise ValueError(
            "fragile_regime column is missing "
            "from C4 trajectory file."
        )

    for regime in [
        0,
        1
    ]:

        regime_df = model_df[
            model_df["fragile_regime"]
            == regime
        ].sort_values(
            stage_column
        )

        if len(regime_df) == 0:
            continue

        if regime == 0:
            label = (
                f"{model} - Stable regime"
            )
        else:
            label = (
                f"{model} - Fragile regime"
            )

        plt.plot(
            regime_df[stage_column],
            regime_df[confidence_column],
            marker="o",
            linewidth=2,
            label=label
        )


plt.xlabel(
    "Progressive Feature-Removal Stage"
)

plt.ylabel(
    "Mean Prediction Confidence"
)

plt.title(
    "C4 Stable and Fragile Regime Confidence Trajectories"
)

plt.xticks(
    range(0, 13)
)

plt.legend()

plt.grid(
    alpha=0.25
)

save_figure(
    "Figure_5_C4_Regime_Trajectory.png"
)


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n" + "=" * 70)
print("FIGURE GENERATION COMPLETE")
print("=" * 70)

print(
    f"\nAll figures saved in:"
)

print(
    f"{FIGURE_DIR}"
)

print("\nGenerated files:")

for filename in sorted(
    os.listdir(FIGURE_DIR)
):

    print(
        f"  - {filename}"
    )

print("""
These figures were generated directly from
the existing experimental results.

No dataset modification was performed.
No model retraining was performed.
No experimental values were changed.
""")