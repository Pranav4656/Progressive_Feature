import os
import numpy as np
import pandas as pd

from scipy.stats import (
    pearsonr,
    spearmanr,
    mannwhitneyu
)


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS_DIR = "results"

SUMMARY_FILE = os.path.join(
    RESULTS_DIR,
    "local_fragility_summary.csv"
)

OUTPUT_FILE = os.path.join(
    RESULTS_DIR,
    "statistical_fragility_validation.csv"
)

BOOTSTRAP_OUTPUT_FILE = os.path.join(
    RESULTS_DIR,
    "bootstrap_FA_difference.csv"
)

HIGH_CONFIDENCE_THRESHOLD = 0.90

N_BOOTSTRAP = 5000

RANDOM_SEED = 42


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("STATISTICAL VALIDATION OF PREDICTION FRAGILITY")
print("=" * 70)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading local fragility summary...")

df = pd.read_csv(
    SUMMARY_FILE
)

print(
    f"Records loaded: {len(df):,}"
)


# ============================================================
# VALIDATE DATA
# ============================================================

required_columns = [
    "model",
    "sample_index",
    "condition",
    "fragile_regime",
    "original_confidence",
    "mean_FA",
    "FT",
    "confidence_drop",
    "prediction_flip_stage"
]

missing = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )


# ============================================================
# CREATE CONFIDENCE GROUP
# ============================================================

df["confidence_group"] = np.where(
    df["original_confidence"]
    >= HIGH_CONFIDENCE_THRESHOLD,
    "High-confidence",
    "Below 0.90"
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def cliffs_delta(x, y):
    """
    Cliff's delta.

    Positive value means values in x tend to be
    larger than values in y.
    """

    x = np.asarray(x)
    y = np.asarray(y)

    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]

    if len(x) == 0 or len(y) == 0:
        return np.nan

    comparisons = (
        x[:, None] > y[None, :]
    ).sum()

    reverse_comparisons = (
        x[:, None] < y[None, :]
    ).sum()

    return (
        comparisons -
        reverse_comparisons
    ) / (len(x) * len(y))


def bootstrap_mean_difference(
    high_values,
    low_values,
    n_bootstrap=5000,
    seed=42
):
    """
    Bootstrap CI for:

        mean(high_values) - mean(low_values)

    """

    high_values = np.asarray(
        high_values,
        dtype=float
    )

    low_values = np.asarray(
        low_values,
        dtype=float
    )

    high_values = high_values[
        ~np.isnan(high_values)
    ]

    low_values = low_values[
        ~np.isnan(low_values)
    ]

    rng = np.random.default_rng(seed)

    observed_difference = (
        np.mean(high_values)
        -
        np.mean(low_values)
    )

    bootstrap_differences = np.empty(
        n_bootstrap
    )

    for i in range(n_bootstrap):

        high_sample = rng.choice(
            high_values,
            size=len(high_values),
            replace=True
        )

        low_sample = rng.choice(
            low_values,
            size=len(low_values),
            replace=True
        )

        bootstrap_differences[i] = (
            np.mean(high_sample)
            -
            np.mean(low_sample)
        )

    lower = np.percentile(
        bootstrap_differences,
        2.5
    )

    upper = np.percentile(
        bootstrap_differences,
        97.5
    )

    return (
        observed_difference,
        lower,
        upper,
        bootstrap_differences
    )


def permutation_test_mean_difference(
    high_values,
    low_values,
    n_permutations=5000,
    seed=42
):
    """
    Two-sided permutation test for difference
    in means.

    H0:
        mean(high) = mean(low)
    """

    high_values = np.asarray(
        high_values,
        dtype=float
    )

    low_values = np.asarray(
        low_values,
        dtype=float
    )

    high_values = high_values[
        ~np.isnan(high_values)
    ]

    low_values = low_values[
        ~np.isnan(low_values)
    ]

    observed = (
        np.mean(high_values)
        -
        np.mean(low_values)
    )

    combined = np.concatenate(
        [
            high_values,
            low_values
        ]
    )

    n_high = len(high_values)

    rng = np.random.default_rng(
        seed
    )

    count = 0

    for _ in range(n_permutations):

        shuffled = rng.permutation(
            combined
        )

        perm_high = shuffled[
            :n_high
        ]

        perm_low = shuffled[
            n_high:
        ]

        difference = (
            np.mean(perm_high)
            -
            np.mean(perm_low)
        )

        if abs(difference) >= abs(observed):
            count += 1

    p_value = (
        count + 1
    ) / (
        n_permutations + 1
    )

    return (
        observed,
        p_value
    )


# ============================================================
# MAIN STATISTICAL ANALYSIS
# ============================================================

results = []

bootstrap_results = []


for model_name in sorted(
    df["model"].unique()
):

    print("\n" + "=" * 70)
    print(
        f"MODEL: {model_name}"
    )
    print("=" * 70)

    model_df = df[
        df["model"] == model_name
    ].copy()

    high = model_df[
        model_df["confidence_group"]
        == "High-confidence"
    ]

    low = model_df[
        model_df["confidence_group"]
        == "Below 0.90"
    ]

    print(
        f"Below 0.90 samples: "
        f"{len(low):,}"
    )

    print(
        f"High-confidence samples: "
        f"{len(high):,}"
    )


    # ========================================================
    # DESCRIPTIVE STATISTICS
    # ========================================================

    high_fa = high[
        "mean_FA"
    ].to_numpy()

    low_fa = low[
        "mean_FA"
    ].to_numpy()

    high_ft = high[
        "FT"
    ].to_numpy()

    low_ft = low[
        "FT"
    ].to_numpy()


    high_conf = high[
        "original_confidence"
    ].to_numpy()

    low_conf = low[
        "original_confidence"
    ].to_numpy()


    high_drop = high[
        "confidence_drop"
    ].to_numpy()

    low_drop = low[
        "confidence_drop"
    ].to_numpy()


    # ========================================================
    # MANN-WHITNEY U TEST FOR FA
    # ========================================================

    mw_fa = mannwhitneyu(
        high_fa,
        low_fa,
        alternative="two-sided"
    )

    print("\nFA Mann-Whitney U test")

    print(
        f"U statistic: "
        f"{mw_fa.statistic:.4f}"
    )

    print(
        f"p-value: "
        f"{mw_fa.pvalue:.8f}"
    )


    # ========================================================
    # MANN-WHITNEY U TEST FOR FT
    # ========================================================

    mw_ft = mannwhitneyu(
        high_ft,
        low_ft,
        alternative="two-sided"
    )

    print("\nFT Mann-Whitney U test")

    print(
        f"U statistic: "
        f"{mw_ft.statistic:.4f}"
    )

    print(
        f"p-value: "
        f"{mw_ft.pvalue:.8f}"
    )


    # ========================================================
    # CONFIDENCE DROP TEST
    # ========================================================

    mw_drop = mannwhitneyu(
        high_drop,
        low_drop,
        alternative="two-sided"
    )

    print(
        "\nConfidence-drop Mann-Whitney U test"
    )

    print(
        f"U statistic: "
        f"{mw_drop.statistic:.4f}"
    )

    print(
        f"p-value: "
        f"{mw_drop.pvalue:.8f}"
    )


    # ========================================================
    # CLIFF'S DELTA
    # ========================================================

    delta_fa = cliffs_delta(
        high_fa,
        low_fa
    )

    delta_ft = cliffs_delta(
        high_ft,
        low_ft
    )

    delta_drop = cliffs_delta(
        high_drop,
        low_drop
    )

    print("\nEffect sizes")

    print(
        f"Cliff's delta (FA): "
        f"{delta_fa:.6f}"
    )

    print(
        f"Cliff's delta (FT): "
        f"{delta_ft:.6f}"
    )

    print(
        f"Cliff's delta (confidence drop): "
        f"{delta_drop:.6f}"
    )


    # ========================================================
    # BOOTSTRAP FA DIFFERENCE
    # ========================================================

    (
        observed_difference,
        ci_lower,
        ci_upper,
        bootstrap_distribution
    ) = bootstrap_mean_difference(
        high_fa,
        low_fa,
        n_bootstrap=N_BOOTSTRAP,
        seed=RANDOM_SEED
    )

    print(
        "\nBootstrap FA difference"
    )

    print(
        f"Observed difference "
        f"(High - Below): "
        f"{observed_difference:.6f}"
    )

    print(
        f"95% bootstrap CI: "
        f"[{ci_lower:.6f}, "
        f"{ci_upper:.6f}]"
    )


    bootstrap_results.append({
        "model": model_name,
        "high_confidence_mean_FA":
            np.mean(high_fa),
        "below_0_90_mean_FA":
            np.mean(low_fa),
        "mean_FA_difference":
            observed_difference,
        "bootstrap_CI_lower":
            ci_lower,
        "bootstrap_CI_upper":
            ci_upper
    })


    # ========================================================
    # PERMUTATION TEST
    # ========================================================

    (
        permutation_difference,
        permutation_p
    ) = permutation_test_mean_difference(
        high_fa,
        low_fa,
        n_permutations=N_BOOTSTRAP,
        seed=RANDOM_SEED
    )

    print(
        "\nPermutation test for FA"
    )

    print(
        f"Observed difference: "
        f"{permutation_difference:.6f}"
    )

    print(
        f"Permutation p-value: "
        f"{permutation_p:.8f}"
    )


    # ========================================================
    # PEARSON CORRELATION
    # ========================================================

    confidence = model_df[
        "original_confidence"
    ].to_numpy()

    fa = model_df[
        "mean_FA"
    ].to_numpy()

    ft = model_df[
        "FT"
    ].to_numpy()

    confidence_drop = model_df[
        "confidence_drop"
    ].to_numpy()


    pearson_fa = pearsonr(
        confidence,
        fa
    )

    spearman_fa = spearmanr(
        confidence,
        fa
    )

    pearson_ft = pearsonr(
        confidence,
        ft
    )

    spearman_ft = spearmanr(
        confidence,
        ft
    )

    pearson_drop = pearsonr(
        confidence,
        confidence_drop
    )

    spearman_drop = spearmanr(
        confidence,
        confidence_drop
    )


    print(
        "\nConfidence vs FA"
    )

    print(
        f"Pearson r = "
        f"{pearson_fa.statistic:.6f}"
    )

    print(
        f"Pearson p = "
        f"{pearson_fa.pvalue:.8f}"
    )

    print(
        f"Spearman rho = "
        f"{spearman_fa.statistic:.6f}"
    )

    print(
        f"Spearman p = "
        f"{spearman_fa.pvalue:.8f}"
    )


    print(
        "\nConfidence vs FT"
    )

    print(
        f"Pearson r = "
        f"{pearson_ft.statistic:.6f}"
    )

    print(
        f"Pearson p = "
        f"{pearson_ft.pvalue:.8f}"
    )

    print(
        f"Spearman rho = "
        f"{spearman_ft.statistic:.6f}"
    )

    print(
        f"Spearman p = "
        f"{spearman_ft.pvalue:.8f}"
    )


    print(
        "\nConfidence vs confidence-drop"
    )

    print(
        f"Pearson r = "
        f"{pearson_drop.statistic:.6f}"
    )

    print(
        f"Pearson p = "
        f"{pearson_drop.pvalue:.8f}"
    )

    print(
        f"Spearman rho = "
        f"{spearman_drop.statistic:.6f}"
    )

    print(
        f"Spearman p = "
        f"{spearman_drop.pvalue:.8f}"
    )


    # ========================================================
    # STORE RESULTS
    # ========================================================

    results.append({

        "model": model_name,

        "n_below_0_90":
            len(low),

        "n_high_confidence":
            len(high),

        "below_0_90_mean_confidence":
            np.mean(low_conf),

        "high_confidence_mean_confidence":
            np.mean(high_conf),

        "below_0_90_mean_FA":
            np.mean(low_fa),

        "high_confidence_mean_FA":
            np.mean(high_fa),

        "FA_difference_high_minus_low":
            observed_difference,

        "FA_MannWhitney_U":
            mw_fa.statistic,

        "FA_MannWhitney_p":
            mw_fa.pvalue,

        "FA_permutation_p":
            permutation_p,

        "FA_Cliffs_delta":
            delta_fa,

        "FA_bootstrap_CI_lower":
            ci_lower,

        "FA_bootstrap_CI_upper":
            ci_upper,

        "below_0_90_mean_FT":
            np.mean(low_ft),

        "high_confidence_mean_FT":
            np.mean(high_ft),

        "FT_MannWhitney_U":
            mw_ft.statistic,

        "FT_MannWhitney_p":
            mw_ft.pvalue,

        "FT_Cliffs_delta":
            delta_ft,

        "below_0_90_mean_confidence_drop":
            np.mean(low_drop),

        "high_confidence_mean_confidence_drop":
            np.mean(high_drop),

        "confidence_drop_MannWhitney_U":
            mw_drop.statistic,

        "confidence_drop_MannWhitney_p":
            mw_drop.pvalue,

        "confidence_drop_Cliffs_delta":
            delta_drop,

        "Pearson_confidence_FA":
            pearson_fa.statistic,

        "Pearson_confidence_FA_p":
            pearson_fa.pvalue,

        "Spearman_confidence_FA":
            spearman_fa.statistic,

        "Spearman_confidence_FA_p":
            spearman_fa.pvalue,

        "Pearson_confidence_FT":
            pearson_ft.statistic,

        "Pearson_confidence_FT_p":
            pearson_ft.pvalue,

        "Spearman_confidence_FT":
            spearman_ft.statistic,

        "Spearman_confidence_FT_p":
            spearman_ft.pvalue,

        "Pearson_confidence_drop":
            pearson_drop.statistic,

        "Pearson_confidence_drop_p":
            pearson_drop.pvalue,

        "Spearman_confidence_drop":
            spearman_drop.statistic,

        "Spearman_confidence_drop_p":
            spearman_drop.pvalue
    })


# ============================================================
# SAVE STATISTICAL RESULTS
# ============================================================

results_df = pd.DataFrame(
    results
)

bootstrap_df = pd.DataFrame(
    bootstrap_results
)

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)

bootstrap_df.to_csv(
    BOOTSTRAP_OUTPUT_FILE,
    index=False
)


# ============================================================
# FINAL SUMMARY TABLE
# ============================================================

print("\n" + "=" * 70)
print("FINAL STATISTICAL SUMMARY")
print("=" * 70)

display_columns = [
    "model",
    "n_below_0_90",
    "n_high_confidence",
    "below_0_90_mean_FA",
    "high_confidence_mean_FA",
    "FA_difference_high_minus_low",
    "FA_MannWhitney_p",
    "FA_permutation_p",
    "FA_Cliffs_delta",
    "FA_bootstrap_CI_lower",
    "FA_bootstrap_CI_upper",
    "below_0_90_mean_FT",
    "high_confidence_mean_FT",
    "FT_MannWhitney_p",
    "Pearson_confidence_FA",
    "Pearson_confidence_FA_p",
    "Spearman_confidence_FA",
    "Spearman_confidence_FA_p"
]

print(
    results_df[
        display_columns
    ].to_string(
        index=False
    )
)


# ============================================================
# INTERPRETATION SUPPORT
# ============================================================

print("\n" + "=" * 70)
print("INTERPRETATION CHECKS")
print("=" * 70)

for _, row in results_df.iterrows():

    model = row["model"]

    print(
        f"\n{model}:"
    )

    if row["FA_MannWhitney_p"] < 0.05:
        print(
            "  FA difference is statistically "
            "significant at alpha = 0.05."
        )
    else:
        print(
            "  FA difference is not statistically "
            "significant at alpha = 0.05."
        )

    if (
        row["FA_bootstrap_CI_lower"] > 0
    ):
        print(
            "  95% bootstrap CI for FA difference "
            "is entirely above zero."
        )

    elif (
        row["FA_bootstrap_CI_upper"] < 0
    ):
        print(
            "  95% bootstrap CI for FA difference "
            "is entirely below zero."
        )

    else:
        print(
            "  95% bootstrap CI for FA difference "
            "includes zero."
        )

    if (
        row["Pearson_confidence_FA_p"]
        < 0.05
    ):
        print(
            "  Confidence-FA Pearson correlation "
            "is statistically significant."
        )

    if (
        row["Spearman_confidence_FA_p"]
        < 0.05
    ):
        print(
            "  Confidence-FA Spearman correlation "
            "is statistically significant."
        )


# ============================================================
# FILE LOCATIONS
# ============================================================

print("\n" + "=" * 70)
print("STATISTICAL VALIDATION COMPLETE")
print("=" * 70)

print(
    f"\nSaved: {OUTPUT_FILE}"
)

print(
    f"Saved: {BOOTSTRAP_OUTPUT_FILE}"
)

print("""
No dataset modification was performed.
No model retraining was performed.
No labels were changed.
No experimental values were manually altered.

The statistical tests were applied directly to
the previously generated prediction-fragility results.
""")