
import pandas as pd
import numpy as np
import joblib
import os

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_FOLDER = os.path.join(SCRIPT_DIR, "models")


# ---------------------------------------------------------------------------
def load_models_and_metadata():
    """Load trained models and metadata. Returns (rf, gb, feature_names, metadata)."""
    try:
        rf_model     = joblib.load(os.path.join(MODEL_FOLDER, "random_forest_model.joblib"))
        gb_model     = joblib.load(os.path.join(MODEL_FOLDER, "gradient_boosting_model.joblib"))
        feature_names = joblib.load(os.path.join(MODEL_FOLDER, "feature_names.joblib"))
        metadata     = joblib.load(os.path.join(MODEL_FOLDER, "metadata.joblib"))

        print("✅ Models loaded successfully!")
        print(f"   Best Model    : {metadata['best_model']}")
        print(f"   Training Date : {metadata['training_date']}")
        print(f"   Features      : {metadata['feature_count']}")
        # BUG FIX: original print showed accuracy but PRD KPI is recall
        rf_rec = metadata.get("rf_recall", "N/A")
        gb_rec = metadata.get("gb_recall", "N/A")
        print(f"   RF Recall     : {rf_rec:.2%}" if isinstance(rf_rec, float) else f"   RF Recall: {rf_rec}")
        print(f"   GB Recall     : {gb_rec:.2%}" if isinstance(gb_rec, float) else f"   GB Recall: {gb_rec}")

        return rf_model, gb_model, feature_names, metadata

    except FileNotFoundError as e:
        print(f"❌ Model file not found: {e}")
        print("   Please train the model first:  python model.py")
        return None, None, None, None


# ---------------------------------------------------------------------------
def preprocess_employee_data(df: pd.DataFrame, feature_names: list) -> pd.DataFrame:
    """
    Mirror of the preprocessing in model.py so inference is consistent
    with training.  Input df may contain raw columns (including Emp_ID,
    Left_Company, etc.) — they are all dropped before returning.
    """
    df = df.copy()

    # Fill numeric NaN with column median
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        if df[col].notna().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    # Department ordinal encoding (must match training)
    dept_map = {
        "Sales": 1, "IT": 2, "HR": 3,
        "Finance": 4, "Engineering": 5, "Design": 6, "Unknown": 0
    }
    if "Department" in df.columns:
        df["Department"] = df["Department"].map(dept_map).fillna(0).astype(int)

    # Date feature
    if "Last_Promotion_Date" in df.columns:
        df["Last_Promotion_Date"] = pd.to_datetime(
            df["Last_Promotion_Date"], errors="coerce"
        )
        df["Last_Promotion_Date"] = df["Last_Promotion_Date"].fillna(pd.Timestamp.today())
        today = pd.Timestamp.today()
        df["Years_Since_Promotion"] = (
            (today - df["Last_Promotion_Date"]).dt.days / 365.0
        )
        df.drop(columns=["Last_Promotion_Date"], inplace=True)

    # Drop columns that were not used during training
    cols_to_drop = [
        'StartDate', 'Title', 'DOB', 'First Name', 'Last Name',
        'Email', 'Phone', 'Date of birth', 'Job Title', 'State',
        'Survey Date', 'Training Date', 'Training Program Name',
        'EmployeeStatus', 'EmployeeType', 'PayZone',
        'EmployeeClassificationType', 'DepartmentType', 'Division',
        'GenderCode', 'RaceDesc', 'MaritalDesc', 'BusinessUnit',
        'Emp_ID', 'Employee ID', 'Left_Company', 'Attrition',
    ]
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])


    for feature in feature_names:
        if feature not in df.columns:
            df[feature] = 0

    # Reorder to match training order, fill any leftover NaN
    df = df[feature_names]
    df = df.fillna(df.median(numeric_only=True))

    return df


# ---------------------------------------------------------------------------
def predict_attrition(employees_df: pd.DataFrame,
                      model_type: str = "best") -> pd.DataFrame | None:
    """
    Predict employee attrition risk.

    Parameters
    ----------
    employees_df : DataFrame with raw employee columns (Emp_ID etc. included).
    model_type   : 'rf', 'gb', or 'best' (selects by recall from metadata).

    Returns
    -------
    DataFrame — original columns + Attrition_Prediction, Attrition_Risk_Score,
    Risk_Level columns appended.
    """
    rf_model, gb_model, feature_names, metadata = load_models_and_metadata()
    if rf_model is None:
        return None

    X = preprocess_employee_data(employees_df, feature_names)


    if model_type == "rf":
        model = rf_model
    elif model_type == "gb":
        model = gb_model
    else:  # "best"
        rf_rec = metadata.get("rf_recall", 0)
        gb_rec = metadata.get("gb_recall", 0)
        model  = rf_model if rf_rec >= gb_rec else gb_model

    predictions   = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    results = employees_df.copy()
    results["Attrition_Prediction"] = predictions
    results["Attrition_Risk_Score"] = probabilities
    results["Risk_Level"] = results["Attrition_Risk_Score"].apply(
        lambda x: "HIGH" if x > 0.7 else ("MEDIUM" if x > 0.4 else "LOW")
    )

    return results


# ---------------------------------------------------------------------------
def main():
    """Example / smoke-test usage."""
    print("=" * 60)
    print("ATTRITION PREDICTION SYSTEM")
    print("=" * 60)


    dataset_file = os.path.join(SCRIPT_DIR, "dataset", "synthetic_hr_dataset.csv")

    if not os.path.exists(dataset_file):
        print(f"❌ Dataset not found: {dataset_file}")
        print("   Run  python gene_hr-data.py  to generate it first.")
        return

    print(f"\n📂 Loading sample employees from: {dataset_file}")
    employees = pd.read_csv(dataset_file).head(10)

    results = predict_attrition(employees, model_type="best")
    if results is None:
        return

    print(f"\n✅ Predictions completed for {len(results)} employees\n")
    print("=" * 60)
    print("PREDICTION RESULTS")
    print("=" * 60)

    display_cols = [
        "Emp_ID", "Age", "Salary", "Overtime_Hours",
        "Attrition_Prediction", "Attrition_Risk_Score", "Risk_Level"
    ]
    existing_cols = [c for c in display_cols if c in results.columns]
    print(results[existing_cols].to_string(index=False))

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    high   = (results["Risk_Level"] == "HIGH").sum()
    medium = (results["Risk_Level"] == "MEDIUM").sum()
    low    = (results["Risk_Level"] == "LOW").sum()
    total  = len(results)
    print(f"HIGH Risk:   {high}  ({high/total*100:.1f}%)")
    print(f"MEDIUM Risk: {medium} ({medium/total*100:.1f}%)")
    print(f"LOW Risk:    {low}  ({low/total*100:.1f}%)")

    output_file = os.path.join(SCRIPT_DIR, "attrition_predictions.csv")
    results.to_csv(output_file, index=False)
    print(f"\n✅ Results saved to: {output_file}")


if __name__ == "__main__":
    main()