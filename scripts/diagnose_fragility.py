import os
import numpy as np
import pandas as pd

from sklearn.feature_selection import mutual_info_classif

RANDOM_STATE = 42
DATA_FILE = "synthetic_fragility_dataset.csv"
RESULTS_DIR = "results"

FEATURES = [f"x{i:02d}" for i in range(1, 13)]

print("=" * 70)
print("FRAGILITY EXPERIMENT DIAGNOSTICS")
print("=" * 70)

# ------------------------------------------------------------
# 1. Load dataset
# ------------------------------------------------------------

print("\nLoading dataset...")

df = pd.read_csv(DATA_FILE)

print(f"Dataset shape: {df.shape}")

print("\nCondition counts:")
print(df["condition"].value_counts().sort_index())

print("\nTarget balance by condition:")
target_balance = (
    df.groupby("condition")["target"]
    .agg(["count", "mean"])
    .rename(columns={"mean": "target_positive_rate"})
)

print(target_balance)

# ------------------------------------------------------------
# 2. Feature-target correlation by condition
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FEATURE-TARGET CORRELATION BY CONDITION")
print("=" * 70)

correlation_rows = []

for condition in sorted(df["condition"].unique()):

    subset = df[df["condition"] == condition]

    for feature in FEATURES:

        corr = subset[feature].corr(subset["target"])

        correlation_rows.append(
            {
                "condition": condition,
                "feature": feature,
                "correlation": corr,
                "abs_correlation": abs(corr),
            }
        )

correlation_df = pd.DataFrame(correlation_rows)

for condition in sorted(correlation_df["condition"].unique()):

    print(f"\n{condition}")

    temp = (
        correlation_df[
            correlation_df["condition"] == condition
        ]
        .sort_values("abs_correlation", ascending=False)
    )

    print(
        temp[
            ["feature", "correlation", "abs_correlation"]
        ].to_string(index=False)
    )

correlation_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "diagnostic_feature_target_correlations.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 3. Mutual information by condition
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("MUTUAL INFORMATION BY CONDITION")
print("=" * 70)

mi_rows = []

for condition in sorted(df["condition"].unique()):

    subset = df[df["condition"] == condition]

    X = subset[FEATURES]
    y = subset["target"]

    mi = mutual_info_classif(
        X,
        y,
        random_state=RANDOM_STATE
    )

    temp = pd.DataFrame(
        {
            "feature": FEATURES,
            "mutual_information": mi,
        }
    ).sort_values(
        "mutual_information",
        ascending=False
    )

    print(f"\n{condition}")
    print(temp.to_string(index=False))

    for _, row in temp.iterrows():

        mi_rows.append(
            {
                "condition": condition,
                "feature": row["feature"],
                "mutual_information": row["mutual_information"],
            }
        )

mi_df = pd.DataFrame(mi_rows)

mi_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "diagnostic_mutual_information.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 4. Feature-feature correlation
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FEATURE-FEATURE CORRELATION")
print("=" * 70)

feature_corr_rows = []

for condition in sorted(df["condition"].unique()):

    subset = df[df["condition"] == condition]

    corr_matrix = subset[FEATURES].corr()

    upper = corr_matrix.where(
        np.triu(
            np.ones(corr_matrix.shape),
            k=1
        ).astype(bool)
    )

    pairs = (
        upper
        .stack()
        .reset_index()
    )

    pairs.columns = [
        "feature_1",
        "feature_2",
        "correlation",
    ]

    pairs["abs_correlation"] = pairs["correlation"].abs()

    pairs = pairs.sort_values(
        "abs_correlation",
        ascending=False
    )

    print(f"\n{condition} — strongest feature correlations")

    print(
        pairs.head(10).to_string(index=False)
    )

    for _, row in pairs.iterrows():

        feature_corr_rows.append(
            {
                "condition": condition,
                "feature_1": row["feature_1"],
                "feature_2": row["feature_2"],
                "correlation": row["correlation"],
                "abs_correlation": row["abs_correlation"],
            }
        )

feature_corr_df = pd.DataFrame(
    feature_corr_rows
)

feature_corr_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "diagnostic_feature_correlations.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 5. Local feature influence
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("LOCAL FEATURE INFLUENCE")
print("=" * 70)

influence_file = os.path.join(
    RESULTS_DIR,
    "local_feature_influence.csv"
)

if os.path.exists(influence_file):

    influence = pd.read_csv(influence_file)

    print("\nInfluence file loaded:")
    print(f"Rows: {len(influence):,}")

    print("\nColumns:")
    print(list(influence.columns))

    # Automatically identify the influence column.
    possible_columns = [
        "influence",
        "local_influence",
        "probability_change",
        "absolute_probability_change",
    ]

    influence_column = None

    for column in possible_columns:

        if column in influence.columns:
            influence_column = column
            break

    if influence_column is not None:

        print(
            f"\nUsing influence column: {influence_column}"
        )

        influence_summary = (
            influence
            .groupby(
                ["model", "condition", "feature"]
            )[influence_column]
            .agg(
                mean_influence="mean",
                median_influence="median",
                max_influence="max",
            )
            .reset_index()
        )

        influence_summary.to_csv(
            os.path.join(
                RESULTS_DIR,
                "diagnostic_local_influence_summary.csv"
            ),
            index=False
        )

        for model in sorted(
            influence["model"].unique()
        ):

            print("\n" + "-" * 60)
            print(f"MODEL: {model}")
            print("-" * 60)

            for condition in sorted(
                influence["condition"].unique()
            ):

                temp = influence_summary[
                    (
                        influence_summary["model"]
                        == model
                    )
                    &
                    (
                        influence_summary["condition"]
                        == condition
                    )
                ].sort_values(
                    "mean_influence",
                    ascending=False
                )

                print(f"\n{condition}")

                print(
                    temp[
                        [
                            "feature",
                            "mean_influence",
                            "median_influence",
                        ]
                    ]
                    .head(12)
                    .to_string(index=False)
                )

    else:

        print(
            "\nWARNING: Could not identify the local "
            "influence column automatically."
        )

else:

    print(
        "\nWARNING: local_feature_influence.csv "
        "was not found."
    )

# ------------------------------------------------------------
# 6. Fragility summary distributions
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FRAGILITY DISTRIBUTIONS")
print("=" * 70)

summary_file = os.path.join(
    RESULTS_DIR,
    "local_fragility_summary.csv"
)

if os.path.exists(summary_file):

    summary = pd.read_csv(summary_file)

    print(
        f"\nFragility summary rows: {len(summary):,}"
    )

    summary_stats = (
        summary
        .groupby(["model", "condition"])
        .agg(
            n=("sample_id", "count"),

            FA_mean=("fragility_area", "mean"),
            FA_std=("fragility_area", "std"),
            FA_q25=("fragility_area", lambda x: x.quantile(0.25)),
            FA_median=("fragility_area", "median"),
            FA_q75=("fragility_area", lambda x: x.quantile(0.75)),
            FA_max=("fragility_area", "max"),

            FT_mean=("fragility_threshold", "mean"),
            FT_std=("fragility_threshold", "std"),
            FT_q25=("fragility_threshold", lambda x: x.quantile(0.25)),
            FT_median=("fragility_threshold", "median"),
            FT_q75=("fragility_threshold", lambda x: x.quantile(0.75)),
            FT_max=("fragility_threshold", "max"),

            confidence_drop_mean=(
                "confidence_drop",
                "mean"
            ),

            confidence_drop_std=(
                "confidence_drop",
                "std"
            ),

            flip_rate=(
                "prediction_flip_stage",
                lambda x: np.mean(x < 13)
            ),
        )
        .reset_index()
    )

    print(
        "\nDetailed distribution statistics:"
    )

    print(
        summary_stats.to_string(index=False)
    )

    summary_stats.to_csv(
        os.path.join(
            RESULTS_DIR,
            "diagnostic_fragility_distributions.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # C4 fragile-regime analysis if available
    # --------------------------------------------------------

    if "fragile_regime" in summary.columns:

        print("\n" + "=" * 70)
        print("C4 FRAGILE-REGIME ANALYSIS")
        print("=" * 70)

        c4 = summary[
            summary["condition"] == "C4"
        ]

        regime_stats = (
            c4
            .groupby(["model", "fragile_regime"])
            .agg(
                n=("sample_id", "count"),
                mean_FA=("fragility_area", "mean"),
                median_FA=("fragility_area", "median"),
                mean_FT=("fragility_threshold", "mean"),
                median_FT=("fragility_threshold", "median"),
                mean_confidence_drop=(
                    "confidence_drop",
                    "mean"
                ),
                flip_rate=(
                    "prediction_flip_stage",
                    lambda x: np.mean(x < 13)
                ),
            )
            .reset_index()
        )

        print(
            regime_stats.to_string(index=False)
        )

        regime_stats.to_csv(
            os.path.join(
                RESULTS_DIR,
                "diagnostic_c4_fragile_regime.csv"
            ),
            index=False
        )

    else:

        print(
            "\nNo fragile_regime column is present "
            "in local_fragility_summary.csv."
        )

else:

    print(
        "\nWARNING: local_fragility_summary.csv "
        "was not found."
    )

# ------------------------------------------------------------
# 7. Top-level diagnostic conclusions
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("DIAGNOSTIC COMPLETE")
print("=" * 70)

print(
    """
Generated diagnostic files:

1. results/diagnostic_feature_target_correlations.csv
2. results/diagnostic_mutual_information.csv
3. results/diagnostic_feature_correlations.csv
4. results/diagnostic_local_influence_summary.csv
5. results/diagnostic_fragility_distributions.csv
6. results/diagnostic_c4_fragile_regime.csv
   (if fragile_regime is available)

These diagnostics are for methodology validation.
They are NOT final paper results yet.
"""
)

print("Done.")