import os
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS_DIR = "results"

OUTPUT_FILE = os.path.join(
    RESULTS_DIR,
    "paper_ready_results_tables.xlsx"
)


# ============================================================
# INPUT FILES
# ============================================================

BASELINE_RESULTS = os.path.join(
    RESULTS_DIR,
    "baseline_model_results.csv"
)

BASELINE_IMPORTANCE = os.path.join(
    RESULTS_DIR,
    "baseline_feature_importance.csv"
)

FRAGILITY_SUMMARY = os.path.join(
    RESULTS_DIR,
    "fragility_by_condition.csv"
)

LOCAL_SUMMARY = os.path.join(
    RESULTS_DIR,
    "local_fragility_by_condition.csv"
)

C4_REGIME = os.path.join(
    RESULTS_DIR,
    "local_fragility_C4_by_regime.csv"
)

CONFIDENCE_GROUPS = os.path.join(
    RESULTS_DIR,
    "confidence_group_fragility_summary.csv"
)

CONFIDENCE_DECILES = os.path.join(
    RESULTS_DIR,
    "confidence_decile_fragility.csv"
)

STATISTICAL = os.path.join(
    RESULTS_DIR,
    "statistical_fragility_validation.csv"
)

BOOTSTRAP = os.path.join(
    RESULTS_DIR,
    "bootstrap_FA_difference.csv"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("GENERATING PAPER-READY RESULTS TABLES")
print("=" * 70)


# ============================================================
# LOAD FILES
# ============================================================

files = {
    "baseline": BASELINE_RESULTS,
    "importance": BASELINE_IMPORTANCE,
    "global": FRAGILITY_SUMMARY,
    "local": LOCAL_SUMMARY,
    "c4": C4_REGIME,
    "groups": CONFIDENCE_GROUPS,
    "deciles": CONFIDENCE_DECILES,
    "statistics": STATISTICAL,
    "bootstrap": BOOTSTRAP
}

loaded = {}

for name, path in files.items():

    if os.path.exists(path):

        loaded[name] = pd.read_csv(path)

        print(
            f"Loaded {name}: "
            f"{len(loaded[name]):,} rows"
        )

    else:

        print(
            f"WARNING: File not found: {path}"
        )


# ============================================================
# CREATE EXCEL WRITER
# ============================================================

with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl"
) as writer:

    # ========================================================
    # TABLE 1
    # BASELINE MODEL PERFORMANCE
    # ========================================================

    if "baseline" in loaded:

        baseline = loaded["baseline"].copy()

        baseline.to_excel(
            writer,
            sheet_name="Table_1_Baseline",
            index=False
        )

        print(
            "Created Table 1: Baseline model performance"
        )


    # ========================================================
    # TABLE 2
    # GLOBAL FRAGILITY BY CONDITION
    # ========================================================

    if "global" in loaded:

        global_df = loaded["global"].copy()

        global_df.to_excel(
            writer,
            sheet_name="Table_2_Global_Fragility",
            index=False
        )

        print(
            "Created Table 2: Global fragility by condition"
        )


    # ========================================================
    # TABLE 3
    # LOCAL FRAGILITY BY CONDITION
    # ========================================================

    if "local" in loaded:

        local_df = loaded["local"].copy()

        local_df.to_excel(
            writer,
            sheet_name="Table_3_Local_Fragility",
            index=False
        )

        print(
            "Created Table 3: Local fragility by condition"
        )


    # ========================================================
    # TABLE 4
    # C4 REGIME COMPARISON
    # ========================================================

    if "c4" in loaded:

        c4_df = loaded["c4"].copy()

        c4_df.to_excel(
            writer,
            sheet_name="Table_4_C4_Regimes",
            index=False
        )

        print(
            "Created Table 4: C4 regime comparison"
        )


    # ========================================================
    # TABLE 5
    # CONFIDENCE GROUP COMPARISON
    # ========================================================

    if "groups" in loaded:

        groups = loaded["groups"].copy()

        groups.to_excel(
            writer,
            sheet_name="Table_5_Confidence_Groups",
            index=False
        )

        print(
            "Created Table 5: Confidence-group comparison"
        )


    # ========================================================
    # TABLE 6
    # STATISTICAL VALIDATION
    # ========================================================

    if "statistics" in loaded:

        stats = loaded["statistics"].copy()

        stats.to_excel(
            writer,
            sheet_name="Table_6_Statistics",
            index=False
        )

        print(
            "Created Table 6: Statistical validation"
        )


    # ========================================================
    # TABLE 7
    # BOOTSTRAP CONFIDENCE INTERVALS
    # ========================================================

    if "bootstrap" in loaded:

        bootstrap = loaded["bootstrap"].copy()

        bootstrap.to_excel(
            writer,
            sheet_name="Table_7_Bootstrap",
            index=False
        )

        print(
            "Created Table 7: Bootstrap confidence intervals"
        )


    # ========================================================
    # TABLE 8
    # CONFIDENCE DECILES
    # ========================================================

    if "deciles" in loaded:

        deciles = loaded["deciles"].copy()

        deciles.to_excel(
            writer,
            sheet_name="Table_8_Confidence_Deciles",
            index=False
        )

        print(
            "Created Table 8: Confidence-decile analysis"
        )


    # ========================================================
    # TABLE 9
    # FEATURE IMPORTANCE
    # ========================================================

    if "importance" in loaded:

        importance = loaded["importance"].copy()

        importance.to_excel(
            writer,
            sheet_name="Table_9_Feature_Importance",
            index=False
        )

        print(
            "Created Table 9: Feature importance"
        )


# ============================================================
# FORMAT EXCEL WORKBOOK
# ============================================================

from openpyxl import load_workbook
from openpyxl.styles import Font, Alignment
from openpyxl.utils import get_column_letter


workbook = load_workbook(
    OUTPUT_FILE
)


for worksheet in workbook.worksheets:

    # Header formatting
    for cell in worksheet[1]:

        cell.font = Font(
            bold=True
        )

        cell.alignment = Alignment(
            horizontal="center",
            vertical="center"
        )


    # Freeze first row
    worksheet.freeze_panes = "A2"


    # Adjust column widths
    for column_cells in worksheet.columns:

        max_length = 0

        column_letter = get_column_letter(
            column_cells[0].column
        )

        for cell in column_cells:

            try:

                value_length = len(
                    str(cell.value)
                )

                if value_length > max_length:
                    max_length = value_length

            except Exception:
                pass

        worksheet.column_dimensions[
            column_letter
        ].width = min(
            max_length + 2,
            35
        )


workbook.save(
    OUTPUT_FILE
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("PAPER TABLE GENERATION COMPLETE")
print("=" * 70)

print(
    f"\nSaved:"
)

print(
    OUTPUT_FILE
)

print("""
The workbook contains the available experimental
tables without modifying any underlying results.

Use these tables as the numerical source when
preparing the Results and Discussion section.
""")