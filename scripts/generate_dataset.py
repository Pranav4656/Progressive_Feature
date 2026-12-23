import os
import numpy as np
import pandas as pd

RANDOM_STATE = 42

N_PER_CONDITION = 50000

OUTPUT_FILE = "synthetic_fragility_dataset.csv"

FEATURES = [f"x{i:02d}" for i in range(1, 13)]

rng = np.random.default_rng(RANDOM_STATE)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def standardize(x):
    x = np.asarray(x, dtype=float)
    return (x - np.mean(x)) / np.std(x)


def generate_base_features(n):
    """
    Generate 12 continuous features with comparable scale.

    Features:
        X1-X2 : potentially dominant features
        X3-X6 : secondary signal features
        X7-X8 : weak/context features
        X9    : weak/context feature
        X10-X12 : noise features

    Some realistic feature correlations are retained,
    while the target-generating mechanism differs by condition.
    """

    # Latent components
    z_main = rng.normal(0, 1, n)
    z_secondary = rng.normal(0, 1, n)
    z_context = rng.normal(0, 1, n)

    # Main features
    x1 = (
        0.75 * z_main
        + 0.45 * rng.normal(0, 1, n)
    )

    x2 = (
        0.70 * z_main
        + 0.50 * rng.normal(0, 1, n)
    )

    # Secondary features
    x3 = (
        0.55 * z_secondary
        + 0.65 * rng.normal(0, 1, n)
    )

    x4 = (
        0.50 * z_secondary
        + 0.70 * rng.normal(0, 1, n)
    )

    x5 = (
        0.55 * z_secondary
        + 0.65 * rng.normal(0, 1, n)
    )

    x6 = (
        0.50 * z_secondary
        + 0.70 * rng.normal(0, 1, n)
    )

    # Weak/context features
    x7 = (
        0.35 * z_context
        + 0.85 * rng.normal(0, 1, n)
    )

    x8 = (
        0.30 * z_context
        + 0.90 * rng.normal(0, 1, n)
    )

    x9 = (
        0.25 * z_context
        + 0.95 * rng.normal(0, 1, n)
    )

    # Noise features.
    # They have normal distributions and comparable variance,
    # rather than being trivially identifiable as noise.
    x10 = rng.normal(0, 1, n)
    x11 = rng.normal(0, 1, n)
    x12 = rng.normal(0, 1, n)

    X = np.column_stack(
        [
            x1,
            x2,
            x3,
            x4,
            x5,
            x6,
            x7,
            x8,
            x9,
            x10,
            x11,
            x12,
        ]
    )

    # Standardize all features to approximately comparable scale.
    for j in range(X.shape[1]):
        X[:, j] = standardize(X[:, j])

    return X


def generate_condition_c1(n):
    """
    C1 — Distributed Stable Signal

    Predictive information is distributed across several features.
    No single feature should dominate the target mechanism.
    """

    X = generate_base_features(n)

    x1 = X[:, 0]
    x2 = X[:, 1]
    x3 = X[:, 2]
    x4 = X[:, 3]
    x5 = X[:, 4]
    x6 = X[:, 5]

    signal = (
        0.85 * x1
        + 0.85 * x2
        + 0.80 * x3
        + 0.80 * x4
        + 0.75 * x5
        + 0.75 * x6
    )

    signal = signal / np.std(signal)

    probability = sigmoid(1.25 * signal)

    y = rng.binomial(1, probability)

    return X, y


def generate_condition_c2(n):
    """
    C2 — Concentrated Signal

    Most predictive information is deliberately concentrated
    in X1 and X2.

    X3-X6 have only weak secondary contribution.
    """

    X = generate_base_features(n)

    x1 = X[:, 0]
    x2 = X[:, 1]
    x3 = X[:, 2]
    x4 = X[:, 3]

    signal = (
        2.20 * x1
        + 2.00 * x2
        + 0.20 * x3
        + 0.15 * x4
    )

    signal = signal / np.std(signal)

    probability = sigmoid(1.30 * signal)

    y = rng.binomial(1, probability)

    return X, y


def generate_condition_c3(n):
    """
    C3 — Noisy Signal

    Useful predictive information is distributed across
    several features, while a larger set of irrelevant
    features is present.

    The noise variables retain ordinary distributions
    and comparable scales.
    """

    X = generate_base_features(n)

    x1 = X[:, 0]
    x2 = X[:, 1]
    x3 = X[:, 2]
    x4 = X[:, 3]
    x5 = X[:, 4]
    x6 = X[:, 5]

    x7 = X[:, 6]
    x8 = X[:, 7]

    signal = (
        0.90 * x1
        + 0.85 * x2
        + 0.80 * x3
        + 0.75 * x4
        + 0.70 * x5
        + 0.65 * x6
        + 0.10 * x7
        + 0.10 * x8
    )

    signal = signal / np.std(signal)

    probability = sigmoid(1.10 * signal)

    y = rng.binomial(1, probability)

    return X, y


def generate_condition_c4(n):
    """
    C4 — Fragile Signal

    A hidden regime determines whether an observation is
    primarily dependent on a concentrated shortcut (X1/X2)
    or on distributed background information.

    fragile_regime is retained for analysis but is NEVER
    included as a model feature.
    """

    X = generate_base_features(n)

    x1 = X[:, 0]
    x2 = X[:, 1]
    x3 = X[:, 2]
    x4 = X[:, 3]
    x5 = X[:, 4]
    x6 = X[:, 5]
    x7 = X[:, 6]
    x8 = X[:, 7]

    # Hidden subgroup.
    # Approximately 30% of observations belong to the
    # fragile shortcut regime.
    fragile_regime = rng.binomial(
        1,
        0.30,
        n
    )

    # Strong shortcut signal.
    shortcut_signal = (
        2.60 * x1
        + 2.40 * x2
    )

    # Distributed background signal.
    background_signal = (
        0.75 * x3
        + 0.70 * x4
        + 0.65 * x5
        + 0.60 * x6
        + 0.45 * x7
        + 0.40 * x8
    )

    # Normalize both components independently.
    shortcut_signal = (
        shortcut_signal
        / np.std(shortcut_signal)
    )

    background_signal = (
        background_signal
        / np.std(background_signal)
    )

    # Fragile subgroup:
    # prediction is dominated by X1/X2.
    fragile_score = (
        2.40 * shortcut_signal
        + 0.20 * background_signal
    )

    # Stable subgroup:
    # prediction depends mainly on distributed information,
    # with only a small shortcut contribution.
    stable_score = (
        1.20 * background_signal
        + 0.20 * shortcut_signal
    )

    signal = np.where(
        fragile_regime == 1,
        fragile_score,
        stable_score
    )

    probability = sigmoid(
        1.15 * signal
    )

    y = rng.binomial(
        1,
        probability
    )

    return X, y, fragile_regime


def build_dataset():
    print("=" * 70)
    print("GENERATING CONTROLLED SYNTHETIC FRAGILITY DATASET")
    print("=" * 70)

    all_frames = []

    # --------------------------------------------------------
    # C1
    # --------------------------------------------------------

    print("\nGenerating C1 — Distributed Stable Signal...")

    X, y = generate_condition_c1(
        N_PER_CONDITION
    )

    c1 = pd.DataFrame(
        X,
        columns=FEATURES
    )

    c1["target"] = y
    c1["condition"] = "C1"

    # Not applicable for C1.
    c1["fragile_regime"] = 0

    all_frames.append(c1)

    # --------------------------------------------------------
    # C2
    # --------------------------------------------------------

    print("Generating C2 — Concentrated Signal...")

    X, y = generate_condition_c2(
        N_PER_CONDITION
    )

    c2 = pd.DataFrame(
        X,
        columns=FEATURES
    )

    c2["target"] = y
    c2["condition"] = "C2"
    c2["fragile_regime"] = 0

    all_frames.append(c2)

    # --------------------------------------------------------
    # C3
    # --------------------------------------------------------

    print("Generating C3 — Noisy Signal...")

    X, y = generate_condition_c3(
        N_PER_CONDITION
    )

    c3 = pd.DataFrame(
        X,
        columns=FEATURES
    )

    c3["target"] = y
    c3["condition"] = "C3"
    c3["fragile_regime"] = 0

    all_frames.append(c3)

    # --------------------------------------------------------
    # C4
    # --------------------------------------------------------

    print("Generating C4 — Fragile Signal...")

    X, y, fragile_regime = generate_condition_c4(
        N_PER_CONDITION
    )

    c4 = pd.DataFrame(
        X,
        columns=FEATURES
    )

    c4["target"] = y
    c4["condition"] = "C4"
    c4["fragile_regime"] = fragile_regime

    all_frames.append(c4)

    # --------------------------------------------------------
    # Combine
    # --------------------------------------------------------

    df = pd.concat(
        all_frames,
        ignore_index=True
    )

    # Create unique sample IDs.
    df.insert(
        0,
        "sample_id",
        np.arange(
            1,
            len(df) + 1
        )
    )

    # Shuffle observations.
    df = df.sample(
        frac=1.0,
        random_state=RANDOM_STATE
    ).reset_index(
        drop=True
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 70)
    print("DATASET GENERATED")
    print("=" * 70)

    print(
        f"\nOutput file: {OUTPUT_FILE}"
    )

    print(
        f"Total samples: {len(df):,}"
    )

    print(
        f"Samples per condition: {N_PER_CONDITION:,}"
    )

    print(
        f"Number of features: {len(FEATURES)}"
    )

    print("\nCondition counts:")
    print(
        df["condition"]
        .value_counts()
        .sort_index()
    )

    print("\nTarget balance:")
    print(
        df.groupby("condition")["target"]
        .mean()
        .rename("positive_rate")
    )

    print("\nC4 fragile-regime distribution:")

    c4_distribution = (
        df[df["condition"] == "C4"]
        ["fragile_regime"]
        .value_counts(normalize=True)
        .sort_index()
    )

    print(c4_distribution)

    print("\nFinal columns:")
    print(
        list(df.columns)
    )

    print("\nDone.")


if __name__ == "__main__":
    build_dataset()