# Progressive Feature Removal

A synthetic-data stress test for classifier stability: train baseline models, progressively remove input features, and measure how predictions and confidence change.

The project compares Random Forest and XGBoost classifiers across four generated data conditions (`C1`-`C4`). Feature-removal experiments replace each removed feature with its training-set median, then record prediction and confidence trajectories.

> **Scope:** This is a controlled synthetic experiment, not a benchmark of real-world data or a claim about model behavior in production.

## Contents

- [Quick start](#quick-start)
- [Experiment design](#experiment-design)
- [Repository layout](#repository-layout)
- [Generated files](#generated-files)
- [Figures](#figures)

## Quick start

Run these commands from the repository root. The full workflow generates a local dataset, verifies it, trains the baselines, runs feature removal, and summarizes the results.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

python scripts\generate_dataset.py
python scripts\verify_dataset.py
python scripts\baseline_models.py
python scripts\progressive_feature_removal.py
python scripts\analysis.py
```

The generator creates `synthetic_fragility_dataset.csv` in the project root (200,000 rows: 50,000 per condition). The dataset and generated CSV results are intentionally not tracked in this repository; rerun the generator and analysis scripts to create them locally.

## Experiment design

| Component | Description |
|---|---|
| Synthetic data | Four conditions, 50,000 samples each, generated with a fixed random seed |
| Model inputs | `x01` through `x12` |
| Excluded metadata | `sample_id`, `condition`, and `fragile_regime` are not model features |
| Baseline models | Random Forest and XGBoost |
| Feature removal | Replace removed features with training-set medians and follow predictions across removal stages |
| Analysis | Summarize confidence, prediction changes, and feature-removal fragility |

## Repository layout

| Path | Purpose |
|---|---|
| `scripts/generate_dataset.py` | Generate the synthetic data locally |
| `scripts/verify_dataset.py` | Check the generated dataset and feature relationships |
| `scripts/baseline_models.py` | Train and evaluate baseline classifiers |
| `scripts/progressive_feature_removal.py` | Run the feature-removal experiment |
| `scripts/analysis.py` | Summarize experiment results and create plots |
| `scripts/` | Additional diagnostic, statistical, and figure-generation scripts |
| `results/figures/` | Included example figures |
| `requirements.txt` | Python dependencies |

## Generated files

The scripts write datasets and analysis tables as CSV files, along with model artifacts and plots. CSV files are ignored by Git, so generated data and results remain local rather than being uploaded. Some downstream analysis scripts expect results from earlier steps; run the main workflow above first.

## Figures

<details>
<summary>View included example figures</summary>

![Confidence versus feature-removal fragility](results/figures/Figure_1_Confidence_vs_FA.png)

![Fragility by confidence group](results/figures/Figure_2_FA_by_Confidence_Group.png)

![Fragility by confidence decile](results/figures/Figure_3_FA_by_Confidence_Decile.png)

![High-confidence feature-removal trajectory](results/figures/Figure_4_High_Confidence_Trajectory.png)

![C4 regime trajectory](results/figures/Figure_5_C4_Regime_Trajectory.png)

</details>
