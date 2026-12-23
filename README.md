# Progressive Feature Removal

**How stable are a model's predictions when its input features are progressively removed?**

This project compares Random Forest and XGBoost models, tracks prediction and confidence changes through feature-removal stages, and summarizes the resulting fragility patterns across four conditions (`C1`-`C4`).

## Explore

- [Get started](#get-started)
- [How the experiment works](#how-the-experiment-works)
- [Project map](#project-map)
- [Results and figures](#results-and-figures)

## Get started

Run the workflow from the repository root. It prepares the input file, checks it, trains the baseline models, runs the removal experiment, and summarizes the outputs.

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

The input-preparation step writes `experiment_data.csv` in the project root. Generated CSV files are excluded from Git; run the workflow locally to create the inputs and result tables.

<details>
<summary><strong>What happens at each step?</strong></summary>

1. **Prepare inputs** — create 200,000 observations across four conditions.
2. **Verify** — check expected rows, conditions, and feature relationships.
3. **Train baselines** — fit Random Forest and XGBoost models.
4. **Remove features progressively** — replace removed feature values with training-set medians and track predictions.
5. **Summarize** — calculate condition-level metrics and create plots.

</details>

## How the experiment works

| Design choice | Details |
|---|---|
| Conditions | Four (`C1`-`C4`), with 50,000 observations per condition |
| Model inputs | `x01` through `x12` |
| Metadata excluded from training | `sample_id`, `condition`, and `fragile_regime` |
| Models | Random Forest and XGBoost |
| Removal baseline | Training-set median for each removed feature |
| Measurements | Prediction trajectories, confidence changes, and fragility summaries |

Results describe this experiment setup and should not be treated as production-model guarantees.

## Project map

| Location | Role |
|---|---|
| `scripts/generate_dataset.py` | Prepare the experiment input file |
| `scripts/verify_dataset.py` | Validate input structure and feature relationships |
| `scripts/baseline_models.py` | Train and evaluate baseline models |
| `scripts/progressive_feature_removal.py` | Run the main feature-removal experiment |
| `scripts/analysis.py` | Summarize results and make plots |
| `scripts/` | Additional diagnostic and statistical analyses |
| `results/figures/` | Included figures |
| `requirements.txt` | Python dependencies |

## Results and figures

Analysis tables are written as CSV files and ignored by Git. Some supplementary scripts depend on outputs from earlier workflow steps, so run the main workflow first.

<details>
<summary><strong>Open the included figures</strong></summary>

### Confidence and fragility

![Confidence versus feature-removal fragility](results/figures/Figure_1_Confidence_vs_FA.png)

### Fragility by confidence group

![Fragility by confidence group](results/figures/Figure_2_FA_by_Confidence_Group.png)

### Fragility by confidence decile

![Fragility by confidence decile](results/figures/Figure_3_FA_by_Confidence_Decile.png)

### High-confidence trajectory

![High-confidence feature-removal trajectory](results/figures/Figure_4_High_Confidence_Trajectory.png)

### C4 regime trajectory

![C4 regime trajectory](results/figures/Figure_5_C4_Regime_Trajectory.png)

</details>
