
import pandas as pd
import numpy as np
import joblib
import os


SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_FOLDER = os.path.join(SCRIPT_DIR, "models")
DATASET_FILE = os.path.join(SCRIPT_DIR, "dataset", "synthetic_hr_dataset.csv")


# ---------------------------------------------------------------------------
def load_models_and_data():
    """Load all models and metadata."""
    rf_model  = joblib.load(os.path.join(MODEL_FOLDER, "random_forest_model.joblib"))
    gb_model  = joblib.load(os.path.join(MODEL_FOLDER, "gradient_boosting_model.joblib"))
    features  = joblib.load(os.path.join(MODEL_FOLDER, "feature_names.joblib"))
    metadata  = joblib.load(os.path.join(MODEL_FOLDER, "metadata.joblib"))
    return rf_model, gb_model, features, metadata


# ---------------------------------------------------------------------------
def _select_model(rf_model, gb_model, metadata, model_type: str):
    """
    BUG FIX: Original logic for model_type='best' fell through to gb_model
    regardless of what 'best_model' was stored in metadata.
    Fixed: respect metadata['best_model'] explicitly.
    """
    if model_type == "rf":
        return rf_model
    if model_type == "gb":
        return gb_model

    best = metadata.get("best_model", "Random Forest")
    return rf_model if best == "Random Forest" else gb_model


# ---------------------------------------------------------------------------
def explain_individual_prediction(employee_id: str, model_type: str = "best"):
    """
    Explain why a specific employee has high / low attrition risk.
    Uses standardised z-score deviations from the whole-dataset baseline as
    a lightweight, SHAP-compatible proxy for feature contribution.
    """
    from predict import predict_attrition, preprocess_employee_data

    employees = pd.read_csv(DATASET_FILE)
    rf_model, gb_model, features, metadata = load_models_and_data()

    # Locate the employee
    emp_col  = "Emp_ID" if "Emp_ID" in employees.columns else "Employee ID"
    employee = employees[employees[emp_col] == employee_id].copy()

    if len(employee) == 0:
        print(f"❌ Employee {employee_id} not found.")
        return None


    results    = predict_attrition(employee, model_type=model_type)
    risk_score = results["Attrition_Risk_Score"].values[0]
    risk_level = results["Risk_Level"].values[0]


    X_emp = preprocess_employee_data(employee, features)

    # Select model
    model = _select_model(rf_model, gb_model, metadata, model_type)

  
    sample_size  = min(500, len(employees))
    baseline_df  = preprocess_employee_data(employees.sample(sample_size, random_state=42), features)
    baseline_mean = baseline_df.mean().values
    baseline_std  = baseline_df.std().values

    # Print header
    print("\n" + "=" * 80)
    print("EMPLOYEE ATTRITION RISK EXPLANATION")
    print("=" * 80)
    print(f"\n👤 EMPLOYEE : {employee_id}")
    print(f"   Department: {employee['Department'].values[0]}")
    print(f"   Age       : {employee['Age'].values[0]}")
    print(f"   Salary    : ₹{employee['Salary'].values[0]:,.0f}")
    print(f"   Overtime  : {employee['Overtime_Hours'].values[0]} hrs/month")

    print(f"\n🎯 PREDICTION:")
    print(f"   Risk Score: {risk_score:.1%}")
    print(f"   Risk Level: {risk_level}")
    if risk_score > 0.7:
        print("   🔴 HIGH RISK — Immediate intervention recommended!")
    elif risk_score > 0.4:
        print("   🟡 MEDIUM RISK — Monitor and consider support")
    else:
        print("   🟢 LOW RISK — Employee appears stable")

    # Compute z-scores
    emp_values = X_emp.values[0]
    deviations = []
    for i, feat in enumerate(features):
        emp_val  = emp_values[i]
        base_val = baseline_mean[i]
        std_val  = baseline_std[i] if baseline_std[i] > 0 else 1.0
        z        = (emp_val - base_val) / std_val
        deviations.append({
            "Feature":        feat,
            "Employee_Value": emp_val,
            "Baseline":       base_val,
            "Std_Dev":        std_val,
            "Z_Score":        z,
            "Abs_Z":          abs(z),
        })

    dev_df = pd.DataFrame(deviations).sort_values("Abs_Z", ascending=False)

    # Top deviating features table
    print(f"\n📊 TOP FACTORS DEVIATING FROM BASELINE:")
    print("-" * 80)
    print(f"{'Rank':<5} {'Feature':<25} {'Employee':>12} {'Baseline':>12} {'Deviation':>12}")
    print("-" * 80)
    for rank, (_, row) in enumerate(dev_df.head(8).iterrows(), 1):
        dev = row["Employee_Value"] - row["Baseline"]
        print(f"{rank:<5} {row['Feature']:<25} {row['Employee_Value']:>12.1f} "
              f"{row['Baseline']:>12.1f} {dev:>+12.1f}")

    # Risk drivers
    print(f"\n🔴 RISK DRIVERS (above baseline):")
    print("-" * 80)
    risk_drivers = dev_df[dev_df["Z_Score"] > 0].head(5)
    if len(risk_drivers) > 0:
        for idx, (_, row) in enumerate(risk_drivers.iterrows(), 1):
            severity = "SEVERE" if row["Z_Score"] > 2 else "SIGNIFICANT" if row["Z_Score"] > 1 else "MODERATE"
            print(f"{idx}. {row['Feature']:<25} {severity:>12} (+{row['Z_Score']:.2f}σ)")
    else:
        print("None — all values are at or below baseline.")

    # Protective factors
    print(f"\n🟢 PROTECTIVE FACTORS (below baseline):")
    print("-" * 80)
    protective = dev_df[dev_df["Z_Score"] < 0].head(5)
    if len(protective) > 0:
        for idx, (_, row) in enumerate(protective.iterrows(), 1):
            severity = "STRONG" if row["Z_Score"] < -1.5 else "GOOD" if row["Z_Score"] < -0.5 else "SLIGHT"
            print(f"{idx}. {row['Feature']:<25} {severity:>12} ({row['Z_Score']:.2f}σ)")
    else:
        print("None — no protective factors identified.")

    # Recommendations
    print(f"\n💡 RECOMMENDATIONS TO REDUCE RISK:")
    print("-" * 80)
    recs = _generate_recommendations(dev_df, employee)
    for i, rec in enumerate(recs, 1):
        print(f"{i}. {rec}")

    return {
        "employee_id":    employee_id,
        "risk_score":     risk_score,
        "risk_level":     risk_level,
        "top_features":   dev_df.head(10),
        "recommendations": recs,
    }


# ---------------------------------------------------------------------------
def _generate_recommendations(dev_df: pd.DataFrame,
                               employee: pd.DataFrame) -> list:
    """Actionable HR recommendations based on z-score deviations."""
    recommendations = []
    risk_factors = dev_df[dev_df["Z_Score"] > 0].head(5)

    for _, row in risk_factors.iterrows():
        feature  = row["Feature"].lower()
        emp_val  = row["Employee_Value"]
        base_val = row["Baseline"]
        z        = row["Z_Score"]

        if "overtime" in feature and z > 0:
            recommendations.append(
                f"⏰ REDUCE OVERTIME: Current {emp_val:.0f} hrs/mo vs baseline "
                f"{base_val:.0f} — target ≤ {base_val * 0.8:.0f} hrs/mo"
            )
        elif "salary" in feature and emp_val < base_val:
            recommendations.append(
                f"💰 REVIEW COMPENSATION: Current ₹{emp_val:,.0f} vs baseline "
                f"₹{base_val:,.0f} — consider a salary adjustment"
            )
        elif "promotion" in feature and emp_val > base_val:
            recommendations.append(
                f"📈 PRIORITY PROMOTION: {emp_val:.1f} yrs since last promotion "
                f"vs baseline {base_val:.1f} — schedule a promotion discussion"
            )
        elif "age" in feature and emp_val < 25:
            recommendations.append(
                f"🎓 CAREER DEVELOPMENT: Young employee (age {emp_val:.0f}) — "
                "build a growth plan and assign mentorship"
            )

    if not recommendations:
        recommendations.append(
            "📋 Schedule regular 1-on-1 check-ins to surface retention concerns."
        )

    return recommendations[:5]


# ---------------------------------------------------------------------------
def compare_employee_to_peers(employee_id: str):
    """Compare an employee's metrics to their department peers."""
    from predict import predict_attrition

    print("\n" + "=" * 80)
    print("PEER COMPARISON ANALYSIS")
    print("=" * 80)

    employees = pd.read_csv(DATASET_FILE)
    emp_col   = "Emp_ID" if "Emp_ID" in employees.columns else "Employee ID"
    employee  = employees[employees[emp_col] == employee_id].copy()

    if len(employee) == 0:
        print(f"❌ Employee {employee_id} not found.")
        return

    dept           = employee["Department"].values[0]
    dept_employees = employees[employees["Department"] == dept]

    dept_results  = predict_attrition(dept_employees)
    emp_result    = predict_attrition(employee)
    emp_risk      = emp_result["Attrition_Risk_Score"].values[0]

    print(f"\n📍 DEPARTMENT : {dept}")
    print(f"   Total       : {len(dept_employees)}")
    print(f"   Avg Risk    : {dept_results['Attrition_Risk_Score'].mean():.1%}")

    print(f"\n📊 EMPLOYEE vs DEPARTMENT AVERAGE:")
    print("-" * 80)
    print(f"{'Metric':<20} {'Employee':>15} {'Dept Avg':>15} {'Comparison':>15}")
    print("-" * 80)

    for label, col in [("Age", "Age"), ("Salary", "Salary"), ("Overtime", "Overtime_Hours")]:
        if col in dept_employees.columns:
            value    = employee[col].values[0]
            dept_avg = dept_employees[col].mean()
            pct_diff = ((value - dept_avg) / dept_avg * 100) if dept_avg != 0 else 0
            print(f"{label:<20} {value:>15.0f} {dept_avg:>15.0f} {pct_diff:>+14.1f}%")

    emp_percentile = (dept_results["Attrition_Risk_Score"] < emp_risk).sum() / len(dept_results) * 100
    print(f"\n{'Risk Ranking':<20} {emp_percentile:>15.0f}th percentile")
    print(f"   (Riskier than {emp_percentile:.0f}% of {dept} employees)")


# ---------------------------------------------------------------------------
def explain_feature_importance_global():
    """Print global feature importance from the Random Forest model."""
    print("\n" + "=" * 80)
    print("GLOBAL FEATURE IMPORTANCE")
    print("=" * 80)
    print("Most important factors driving attrition predictions across ALL employees.\n")

    rf_model, _, features, _ = load_models_and_data()
    importances = rf_model.feature_importances_
    sorted_idx  = np.argsort(importances)[::-1]

    print(f"{'Rank':<5} {'Feature':<30} {'Importance':>15} {'Impact':>15}")
    print("-" * 80)
    for rank, idx in enumerate(sorted_idx[:15], 1):
        imp   = importances[idx]
        level = "🔴 CRITICAL" if imp > 0.15 else "🟠 HIGH" if imp > 0.05 else "🟡 MEDIUM"
        print(f"{rank:<5} {features[idx]:<30} {imp:>15.4f} {level:>15}")


# ---------------------------------------------------------------------------
def main():
    print("\n" + "=" * 80)
    print("PHASE 3: EXPLAINABILITY & INTERPRETABILITY")
    print("Understanding Why Employees Are At-Risk")
    print("=" * 80)

    explain_feature_importance_global()

    high_risk_employees = ["EMP1002", "EMP1056", "EMP1018"]

    print("\n" + "=" * 80)
    print("ANALYSING HIGH-RISK EMPLOYEES")
    print("=" * 80)

    for emp_id in high_risk_employees[:2]:
        try:
            result = explain_individual_prediction(emp_id, model_type="best")
            compare_employee_to_peers(emp_id)
            print("\n" + "=" * 80)
        except Exception as e:
            print(f"⚠️  Error analysing {emp_id}: {e}")

    print("\n✅ EXPLAINABILITY ANALYSIS COMPLETE!")
    print("=" * 80)


if __name__ == "__main__":
    main()