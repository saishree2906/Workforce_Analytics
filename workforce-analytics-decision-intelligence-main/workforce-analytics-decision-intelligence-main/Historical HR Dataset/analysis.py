# ====================================================
# Advanced Model Analysis & Insights
# Tendworks Private Limited
# ====================================================

import pandas as pd
import numpy as np
import joblib
import os
from predict import predict_attrition

# BUG FIX: Absolute Windows path replaced with script-relative path
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_FOLDER = os.path.join(SCRIPT_DIR, "models")
DATASET_FILE = os.path.join(SCRIPT_DIR, "dataset", "synthetic_hr_dataset.csv")


def load_models():
    """Load all models."""
    rf_model  = joblib.load(os.path.join(MODEL_FOLDER, "random_forest_model.joblib"))
    gb_model  = joblib.load(os.path.join(MODEL_FOLDER, "gradient_boosting_model.joblib"))
    features  = joblib.load(os.path.join(MODEL_FOLDER, "feature_names.joblib"))
    metadata  = joblib.load(os.path.join(MODEL_FOLDER, "metadata.joblib"))
    return rf_model, gb_model, features, metadata


def show_feature_importance():
    """Display top factors predicting attrition."""
    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("=" * 60)

    rf_model, _, features, _ = load_models()
    importances = rf_model.feature_importances_
    sorted_idx  = np.argsort(importances)[::-1]

    print("\nTop 15 Factors Predicting Attrition:")
    print("-" * 60)
    for i, idx in enumerate(sorted_idx[:15], 1):
        print(f"{i:2d}. {features[idx]:<30} : {importances[idx]:.4f}")


def segment_by_risk(employees_file: str):
    """Segment employees by risk level."""
    print("\n" + "=" * 60)
    print("RISK SEGMENTATION ANALYSIS")
    print("=" * 60)

    if not os.path.exists(employees_file):
        print(f"❌ File not found: {employees_file}")
        return None

    employees = pd.read_csv(employees_file)
    results   = predict_attrition(employees)

    high_risk   = results[results["Risk_Level"] == "HIGH"]
    medium_risk = results[results["Risk_Level"] == "MEDIUM"]
    low_risk    = results[results["Risk_Level"] == "LOW"]

    print(f"\n📊 EMPLOYEE SEGMENTATION ({len(results)} total):")
    print(f"   🔴 HIGH Risk   : {len(high_risk):4d} ({len(high_risk)/len(results)*100:5.1f}%)")
    print(f"   🟡 MEDIUM Risk : {len(medium_risk):4d} ({len(medium_risk)/len(results)*100:5.1f}%)")
    print(f"   🟢 LOW Risk    : {len(low_risk):4d} ({len(low_risk)/len(results)*100:5.1f}%)")

    print("\n" + "-" * 60)
    print("HIGH RISK EMPLOYEES (Immediate Action Required)")
    print("-" * 60)
    if len(high_risk) > 0:
        cols = [c for c in ["Emp_ID", "Age", "Salary", "Overtime_Hours", "Attrition_Risk_Score"]
                if c in high_risk.columns]
        print(high_risk[cols].head(10).to_string(index=False))
    else:
        print("✅ No high-risk employees detected!")

    if "Department" in results.columns:
        print("\n" + "-" * 60)
        print("RISK BY DEPARTMENT")
        print("-" * 60)
        dept_stats = (
            results.groupby("Department")
            .agg(
                Avg_Risk=("Attrition_Risk_Score", "mean"),
                Max_Risk=("Attrition_Risk_Score", "max"),
                Count=("Attrition_Risk_Score", "count"),
            )
            .round(3)
            .sort_values("Avg_Risk", ascending=False)
        )
        print(dept_stats.to_string())

    return results


def what_if_analysis(employee_id: str, changes: dict):
    """
    Compare predictions before/after changes to an employee's attributes.

    Example
    -------
    what_if_analysis('EMP1002', {'Overtime_Hours': 25})
    """
    print("\n" + "=" * 60)
    print("WHAT-IF SCENARIO ANALYSIS")
    print("=" * 60)

    # BUG FIX: Absolute path replaced with relative path
    if not os.path.exists(DATASET_FILE):
        print(f"❌ File not found: {DATASET_FILE}")
        return

    employees   = pd.read_csv(DATASET_FILE)
    emp_id_col  = "Emp_ID" if "Emp_ID" in employees.columns else "Employee ID"
    original    = employees[employees[emp_id_col] == employee_id].copy()

    if len(original) == 0:
        print(f"❌ Employee {employee_id} not found.")
        return

    before       = predict_attrition(original, model_type="best")
    before_risk  = before["Attrition_Risk_Score"].values[0]
    before_level = before["Risk_Level"].values[0]

    print(f"\n📋 CURRENT STATE ({employee_id}):")
    print(f"   Risk Score : {before_risk:.2%}")
    print(f"   Risk Level : {before_level}")
    for col in ["Age", "Salary", "Overtime_Hours", "Department"]:
        if col in original.columns:
            print(f"   {col:<18}: {original[col].values[0]}")

    # Apply changes
    modified = original.copy()
    for key, value in changes.items():
        if key in modified.columns:
            modified[key] = value

    after       = predict_attrition(modified, model_type="best")
    after_risk  = after["Attrition_Risk_Score"].values[0]
    after_level = after["Risk_Level"].values[0]

    print(f"\n✨ AFTER CHANGES:")
    print(f"   Risk Score : {after_risk:.2%}")
    print(f"   Risk Level : {after_level}")
    for key, value in changes.items():
        print(f"   {key:<18}: {value}")

    impact = ((before_risk - after_risk) / before_risk * 100) if before_risk > 0 else 0
    print(f"\n📈 IMPACT: {impact:+.1f}%")
    if impact > 0:
        print("   ✅ Risk REDUCED — Good intervention!")
    elif impact < 0:
        print("   ⚠️  Risk INCREASED — Reconsider.")
    else:
        print("   ➡️  No change in risk.")


def model_comparison():
    """Compare Random Forest vs Gradient Boosting."""
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    _, _, _, metadata = load_models()

    print(f"\nRandom Forest:")
    print(f"  Accuracy : {metadata['rf_accuracy']:.1%}")
    # BUG FIX: recall was never stored in old metadata; guard with .get()
    print(f"  Recall   : {metadata.get('rf_recall', 'N/A (retrain to populate)')}")

    print(f"\nGradient Boosting:")
    print(f"  Accuracy : {metadata['gb_accuracy']:.1%}")
    print(f"  Recall   : {metadata.get('gb_recall', 'N/A (retrain to populate)')}")

    print(f"\n🏆 Best Model  : {metadata['best_model']}")
    print(f"   Trained     : {metadata['training_date']}")
    print(f"   Features    : {metadata['feature_count']}")


def main():
    print("\n" + "=" * 60)
    print("HR ATTRITION MODEL — ANALYSIS SUITE")
    print("=" * 60)

    show_feature_importance()
    segment_by_risk(DATASET_FILE)
    model_comparison()

    print("\n" + "=" * 60)
    print("WHAT-IF SCENARIO EXAMPLES")
    print("=" * 60)

    # Scenario 1: Reduce overtime for EMP1002
    what_if_analysis("EMP1002", {"Overtime_Hours": 25})

    # Scenario 2: Recent promotion for EMP1003
    what_if_analysis("EMP1003", {"Last_Promotion_Date": "2026-01-01"})

    print("\n" + "=" * 60)
    print("✅ Analysis Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()