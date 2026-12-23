import os
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS_DIR = "results"

INFLUENCE_FILE = os.path.join(
    RESULTS_DIR,
    "local_feature_influence.csv"
)

SUMMARY_FILE = os.path.join(
    RESULTS_DIR,
    "local_fragility_summary.csv"
)

FEATURES = [
    "x01", "x02", "x03", "x04",
    "x05", "x06", "x07", "x08",
    "x09", "x10", "x11", "x12"
]


# ============================================================
# LOAD RESULTS
# ============================================================

print("=" * 70)
print("LOCAL FRAGILITY DIAGNOSTIC")
print("=" * 70)

print("\nLoading local feature influence results...")

influence = pd.read_csv(INFLUENCE_FILE)

print(
    f"Influence records: {len(influence):,}"
)

print("\nLoading local prediction summary...")

summary = pd.read_csv(SUMMARY_FILE)

print(
    f"Summary records: {len(summary):,}"
)


# ============================================================
# BASIC VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("BASIC CHECKS")
print("=" * 70)

print("\nModels:")
print(influence["model"].value_counts())

print("\nConditions:")
print(influence["condition"].value_counts())

print("\nC4 regimes:")
print(
    influence[
        influence["condition"] == "C4"
    ]["fragile_regime"]
    .value_counts()
    .sort_index()
)


# ============================================================
# CALCULATE LOCAL RANK
# ============================================================

print("\n" + "=" * 70)
print("CALCULATING LOCAL FEATURE RANKS")
print("=" * 70)

influence["local_rank"] = (
    influence
    .groupby(
        ["model", "sample_index"]
    )["local_influence"]
    .rank(
        ascending=False,
        method="first"
    )
)


# ============================================================
# C4 FEATURE INFLUENCE BY REGIME
# ============================================================

print("\n" + "=" * 70)
print("C4 LOCAL FEATURE INFLUENCE BY REGIME")
print("=" * 70)

c4 = influence[
    influence["condition"] == "C4"
].copy()

c4_influence = (
    c4
    .groupby(
        [
            "model",
            "fragile_regime",
            "feature"
        ],
        as_index=False
    )
    .agg(
        mean_influence=(
            "local_influence",
            "mean"
        ),
        median_influence=(
            "local_influence",
            "median"
        ),
        mean_rank=(
            "local_rank",
            "mean"
        )
    )
)

print(
    c4_influence
    .sort_values(
        [
            "model",
            "fragile_regime",
            "mean_influence"
        ],
        ascending=[
            True,
            True,
            False
        ]
    )
    .to_string(index=False)
)


# ============================================================
# TOP FEATURE FREQUENCY
# ============================================================

print("\n" + "=" * 70)
print("C4 TOP LOCAL FEATURE FREQUENCY")
print("=" * 70)

top_features = c4[
    c4["local_rank"] == 1
].copy()

top_frequency = (
    top_features
    .groupby(
        [
            "model",
            "fragile_regime",
            "feature"
        ],
        as_index=False
    )
    .size()
    .rename(
        columns={
            "size": "top1_count"
        }
    )
)

top_frequency["top1_rate"] = (
    top_frequency["top1_count"]
    /
    c4.groupby(
        ["model", "fragile_regime"]
    )["sample_index"]
    .nunique()
    .reindex(
        pd.MultiIndex.from_frame(
            top_frequency[
                [
                    "model",
                    "fragile_regime"
                ]
            ]
        )
    )
    .to_numpy()
)

print(
    top_frequency
    .sort_values(
        [
            "model",
            "fragile_regime",
            "top1_rate"
        ],
        ascending=[
            True,
            True,
            False
        ]
    )
    .to_string(index=False)
)


# ============================================================
# TOP-2 FEATURE FREQUENCY
# ============================================================

print("\n" + "=" * 70)
print("C4 TOP-2 LOCAL FEATURE FREQUENCY")
print("=" * 70)

top2 = c4[
    c4["local_rank"] <= 2
].copy()

top2_frequency = (
    top2
    .groupby(
        [
            "model",
            "fragile_regime",
            "feature"
        ],
        as_index=False
    )
    .size()
    .rename(
        columns={
            "size": "top2_count"
        }
    )
)

regime_counts = (
    c4.groupby(
        ["model", "fragile_regime"]
    )["sample_index"]
    .nunique()
    .reset_index(
        name="n_samples"
    )
)

top2_frequency = top2_frequency.merge(
    regime_counts,
    on=[
        "model",
        "fragile_regime"
    ],
    how="left"
)

top2_frequency["top2_rate"] = (
    top2_frequency["top2_count"]
    /
    top2_frequency["n_samples"]
)

print(
    top2_frequency
    .sort_values(
        [
            "model",
            "fragile_regime",
            "top2_rate"
        ],
        ascending=[
            True,
            True,
            False
        ]
    )
    .to_string(index=False)
)


# ============================================================
# X1/X2 DOMINANCE
# ============================================================

print("\n" + "=" * 70)
print("C4 X1/X2 LOCAL DOMINANCE")
print("=" * 70)

c4["is_x1_x2"] = c4["feature"].isin(
    ["x01", "x02"]
)

x12_summary = (
    c4
    .groupby(
        [
            "model",
            "fragile_regime",
            "sample_index"
        ]
    )
    .apply(
        lambda g: pd.Series({
            "x12_influence_sum": g.loc[
                g["is_x1_x2"],
                "local_influence"
            ].sum(),

            "total_influence": g[
                "local_influence"
            ].sum(),

            "x12_top2_count": (
                g.loc[
                    g["is_x1_x2"],
                    "local_rank"
                ] <= 2
            ).sum()
        }),
        include_groups=False
    )
    .reset_index()
)

x12_summary["x12_influence_share"] = (
    x12_summary["x12_influence_sum"]
    /
    x12_summary["total_influence"]
)

x12_summary["x12_in_top2"] = (
    x12_summary["x12_top2_count"] > 0
).astype(int)

print(
    x12_summary
    .groupby(
        [
            "model",
            "fragile_regime"
        ]
    )
    .agg(
        mean_x12_influence_share=(
            "x12_influence_share",
            "mean"
        ),
        median_x12_influence_share=(
            "x12_influence_share",
            "median"
        ),
        x12_top2_rate=(
            "x12_in_top2",
            "mean"
        )
    )
    .reset_index()
    .to_string(index=False)
)


# ============================================================
# X3-X8 DOMINANCE
# ============================================================

print("\n" + "=" * 70)
print("C4 X3-X8 LOCAL DOMINANCE")
print("=" * 70)

c4["is_x3_x8"] = c4["feature"].isin(
    [
        "x03",
        "x04",
        "x05",
        "x06",
        "x07",
        "x08"
    ]
)

x38_summary = (
    c4
    .groupby(
        [
            "model",
            "fragile_regime",
            "sample_index"
        ]
    )
    .apply(
        lambda g: pd.Series({
            "x38_influence_sum": g.loc[
                g["is_x3_x8"],
                "local_influence"
            ].sum(),

            "total_influence": g[
                "local_influence"
            ].sum()
        }),
        include_groups=False
    )
    .reset_index()
)

x38_summary["x38_influence_share"] = (
    x38_summary["x38_influence_sum"]
    /
    x38_summary["total_influence"]
)

print(
    x38_summary
    .groupby(
        [
            "model",
            "fragile_regime"
        ]
    )["x38_influence_share"]
    .agg(
        [
            "mean",
            "median"
        ]
    )
    .reset_index()
    .to_string(index=False)
)


# ============================================================
# LOCAL RANK OF X1/X2
# ============================================================

print("\n" + "=" * 70)
print("C4 LOCAL RANK OF X1 AND X2")
print("=" * 70)

x12_rank = c4[
    c4["feature"].isin(
        ["x01", "x02"]
    )
]

print(
    x12_rank
    .groupby(
        [
            "model",
            "fragile_regime",
            "feature"
        ]
    )["local_rank"]
    .agg(
        [
            "mean",
            "median",
            "min",
            "max"
        ]
    )
    .reset_index()
    .to_string(index=False)
)


# ============================================================
# FRAGILITY METRICS BY REGIME
# ============================================================

print("\n" + "=" * 70)
print("C4 FRAGILITY METRICS BY REGIME")
print("=" * 70)

c4_summary = summary[
    summary["condition"] == "C4"
].copy()

regime_metrics = (
    c4_summary
    .groupby(
        [
            "model",
            "fragile_regime"
        ],
        as_index=False
    )
    .agg(
        n=("sample_index", "count"),
        mean_FA=("mean_FA", "mean"),
        median_FA=("mean_FA", "median"),
        mean_FT=("FT", "mean"),
        median_FT=("FT", "median"),
        mean_confidence=(
            "original_confidence",
            "mean"
        ),
        median_confidence=(
            "original_confidence",
            "median"
        ),
        mean_confidence_drop=(
            "confidence_drop",
            "mean"
        ),
        flip_rate=(
            "prediction_flip_stage",
            lambda x: np.mean(
                x <= 12
            )
        )
    )
)

print(
    regime_metrics.to_string(
        index=False
    )
)


# ============================================================
# CONFIDENCE VS FRAGILITY
# ============================================================

print("\n" + "=" * 70)
print("HIGH-CONFIDENCE FRAGILITY CHECK")
print("=" * 70)

confidence_thresholds = [
    0.70,
    0.75,
    0.80,
    0.85,
    0.90
]

for model in sorted(
    c4_summary["model"].unique()
):

    print(
        f"\n{model}"
    )

    model_data = c4_summary[
        c4_summary["model"] == model
    ]

    for threshold in confidence_thresholds:

        subset = model_data[
            model_data[
                "original_confidence"
            ] >= threshold
        ]

        if len(subset) == 0:

            print(
                f"Confidence >= {threshold:.2f}: "
                f"no samples"
            )

            continue

        print(
            f"Confidence >= {threshold:.2f}: "
            f"n={len(subset)}, "
            f"mean_FA={subset['mean_FA'].mean():.6f}, "
            f"mean_FT={subset['FT'].mean():.4f}"
        )


# ============================================================
# SAVE DIAGNOSTIC FILES
# ============================================================

c4_influence_path = os.path.join(
    RESULTS_DIR,
    "diagnostic_C4_feature_influence.csv"
)

top_frequency_path = os.path.join(
    RESULTS_DIR,
    "diagnostic_C4_top_feature_frequency.csv"
)

x12_path = os.path.join(
    RESULTS_DIR,
    "diagnostic_C4_x12_dominance.csv"
)

regime_metrics_path = os.path.join(
    RESULTS_DIR,
    "diagnostic_C4_regime_metrics.csv"
)

c4_influence.to_csv(
    c4_influence_path,
    index=False
)

top_frequency.to_csv(
    top_frequency_path,
    index=False
)

x12_summary.to_csv(
    x12_path,
    index=False
)

regime_metrics.to_csv(
    regime_metrics_path,
    index=False
)


# ============================================================
# FINAL INTERPRETATION GUIDE
# ============================================================

print("\n" + "=" * 70)
print("DIAGNOSTIC COMPLETE")
print("=" * 70)

print("""
Interpretation guide:

1. C4 fragile regime should show stronger local influence
   from X1/X2 than C4 stable regime.

2. C4 stable regime should show stronger local influence
   from X3-X8.

3. If X1/X2 are NOT substantially more influential in
   fragile_regime = 1, the model is not learning the intended
   shortcut structure strongly enough.

4. If X1/X2 ARE strongly dominant in fragile_regime = 1 but
   FA/FT still do not separate the groups, the issue is more
   likely related to the fragility measurement procedure.

5. High-confidence results are especially important because
   the research question concerns predictions that may appear
   confident while being structurally fragile.

No dataset modification should be made until these results
have been inspected.
""")

print("\nSaved diagnostic files:")
print(f"  {c4_influence_path}")
print(f"  {top_frequency_path}")
print(f"  {x12_path}")
print(f"  {regime_metrics_path}")

print("\nDone.")