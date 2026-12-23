PROGRESSIVE FEATURE REMOVAL STRESS TESTING
==============================================

1. Open this folder in VS Code.
2. PowerShell:
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt

3. Generate the synthetic dataset:
   python scripts\generate_dataset.py

4. Run baseline:
   python scripts\baseline_models.py

5. Run progressive feature-removal experiment:
   python scripts\progressive_feature_removal.py

6. Run analysis:
   python scripts\analysis.py

The generated dataset is saved as synthetic_fragility_dataset.csv in this folder.

The model inputs are x01-x12 only. sample_id and condition are excluded.
