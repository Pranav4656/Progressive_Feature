import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

DATA_FILE = "synthetic_fragility_dataset.csv"

FEATURES = [f"x{i:02d}" for i in range(1, 13)]


print("=" * 70)
print("DATASET VERIFICATION")
print("=" * 70)

# ------------------------------------------------------------
# Load dataset
# ------------------------------------------------------------

print("\nLoading dataset...")

df = pd.read_csv(DATA_FILE)

print(f"Dataset shape: {df.shape}")

# ------------------------------------------------------------
# Basic checks
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("BASIC DATASET CHECKS")
print("=" * 70)

print("\nColumns:")
print(list(df.columns))

print("\nMissing values:")

missing = df.isnull().sum()

print(
    missing[missing > 0]
    if missing.sum() > 0
    else "No missing values."
)

print("\nDuplicate rows:", df.duplicated().sum())

print("\nCondition counts:")
print(
    df["condition"]
    .value_counts()
    .sort_index()
)

print("\nTarget balance:")
print(
    df.groupby("condition")["target"]
    .agg(
        count="count",
        positive_rate="mean"
    )
)

# ------------------------------------------------------------
# C4 hidden regime
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("C4 FRAGILE-REGIME CHECK")
print("=" * 70)

c4 = df[df["condition"] == "C4"]

print("\nC4 regime counts:")
print(
    c4["fragile_regime"]
    .value_counts()
    .sort_index()
)

print("\nC4 regime proportions:")
print(
    c4["fragile_regime"]
    .value_counts(normalize=True)
    .sort_index()
)

print("\nC4 target balance by regime:")
print(
    c4.groupby("fragile_regime")["target"]
    .agg(
        count="count",
        positive_rate="mean"
    )
)

# ------------------------------------------------------------
# Feature-target correlations
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FEATURE-TARGET CORRELATIONS")
print("=" * 70)

correlation_rows = []

for condition in sorted(df["condition"].unique()):

    subset = df[
        df["condition"] == condition
    ]

    print(f"\n{condition}")

    rows = []

    for feature in FEATURES:

        corr = subset[feature].corr(
            subset["target"]
        )

        rows.append(
            {
                "feature": feature,
                "correlation": corr,
                "abs_correlation": abs(corr)
            }
        )

        correlation_rows.append(
            {
                "condition": condition,
                "feature": feature,
                "correlation": corr,
                "abs_correlation": abs(corr)
            }
        )

    result = (
        pd.DataFrame(rows)
        .sort_values(
            "abs_correlation",
            ascending=False
        )
    )

    print(
        result.to_string(
            index=False
        )
    )

correlation_df = pd.DataFrame(
    correlation_rows
)

correlation_df.to_csv(
    "results/verification_feature_target_correlation.csv",
    index=False
)

# ------------------------------------------------------------
# Mutual information
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("MUTUAL INFORMATION")
print("=" * 70)

mi_rows = []

for condition in sorted(df["condition"].unique()):

    subset = df[
        df["condition"] == condition
    ]

    X = subset[FEATURES]
    y = subset["target"]

    mi = mutual_info_classif(
        X,
        y,
        random_state=42
    )

    result = pd.DataFrame(
        {
            "feature": FEATURES,
            "mutual_information": mi
        }
    ).sort_values(
        "mutual_information",
        ascending=False
    )

    print(f"\n{condition}")

    print(
        result.to_string(
            index=False
        )
    )

    for _, row in result.iterrows():

        mi_rows.append(
            {
                "condition": condition,
                "feature": row["feature"],
                "mutual_information": row[
                    "mutual_information"
                ]
            }
        )

mi_df = pd.DataFrame(mi_rows)

mi_df.to_csv(
    "results/verification_mutual_information.csv",
    index=False
)

# ------------------------------------------------------------
# C4 fragile vs stable regime
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("C4 FEATURE-TARGET CORRELATION BY REGIME")
print("=" * 70)

for regime in [0, 1]:

    subset = c4[
        c4["fragile_regime"] == regime
    ]

    print(
        f"\nC4 regime = {regime}"
    )

    rows = []

    for feature in FEATURES:

        corr = subset[feature].corr(
            subset["target"]
        )

        rows.append(
            {
                "feature": feature,
                "correlation": corr,
                "abs_correlation": abs(corr)
            }
        )

    result = (
        pd.DataFrame(rows)
        .sort_values(
            "abs_correlation",
            ascending=False
        )
    )

    print(
        result.to_string(
            index=False
        )
    )

# ------------------------------------------------------------
# Feature scale check
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FEATURE SCALE CHECK")
print("=" * 70)

scale_check = df[FEATURES].agg(
    ["mean", "std", "min", "max"]
).T

print(
    scale_check.to_string()
)

# ------------------------------------------------------------
# Final checks
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("VERIFICATION COMPLETE")
print("=" * 70)

print(
    """
The dataset should now satisfy:

C1:
Distributed predictive signal across several features.

C2:
Strong concentration of predictive information in X1/X2.

C3:
Useful signal across several features with additional
irrelevant/noisy variables.

C4:
Strong X1/X2 shortcut in the fragile subgroup, while the
stable subgroup relies more on distributed background signal.

The fragile_regime variable is metadata only and must NOT
be supplied to the machine-learning models.
"""
)

print("Done.")