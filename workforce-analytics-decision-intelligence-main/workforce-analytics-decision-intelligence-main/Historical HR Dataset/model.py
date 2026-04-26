

import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, recall_score,
                             classification_report, confusion_matrix,
                             roc_auc_score)
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

# ---------------------------------------------------------------------------
SCRIPT_DIR     = os.path.dirname(os.path.abspath(__file__))

DATASET_FILE   = os.path.join(SCRIPT_DIR, "dataset", "synthetic_hr_dataset.csv")
MODEL_FOLDER   = os.path.join(SCRIPT_DIR, "models")
RANDOM_STATE   = 42

os.makedirs(MODEL_FOLDER, exist_ok=True)


# ---------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    """Load only the PRD-spec synthetic HR dataset."""
    if not os.path.exists(DATASET_FILE):
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_FILE}\n"
            "Run  python gene_hr-data.py  first."
        )
    df = pd.read_csv(DATASET_FILE)
    print(f"Loaded: {os.path.basename(DATASET_FILE)}  shape={df.shape}")
    return df


# ---------------------------------------------------------------------------
def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess the synthetic HR dataset.
    Columns: Emp_ID, Age, Department, Salary, Last_Promotion_Date,
             Overtime_Hours, Left_Company
    """
    df = df.copy()

    # Drop non-predictive ID
    df = df.drop(columns=["Emp_ID"], errors="ignore")

    # Date -> numeric feature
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


    dept_map = {
        "Sales": 1, "IT": 2, "HR": 3,
        "Finance": 4, "Engineering": 5, "Design": 6
    }
    if "Department" in df.columns:
        df["Department"] = df["Department"].map(dept_map).fillna(0).astype(int)

    # Drop rows with missing target
    df = df.dropna(subset=["Left_Company"])

    # Fill any remaining NaN with median
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    return df


# ---------------------------------------------------------------------------
def find_best_threshold(model, X_val, y_val, min_recall: float = 0.70) -> float:
    """
    Find the threshold that:
      1. Achieves recall >= min_recall
      2. Maximises F1 score among those thresholds  (keeps accuracy healthy)
      3. Never goes below 0.25  (prevents threshold=0.12 style over-flagging)

    A threshold of 0.12 means almost everyone is flagged as leaving —
    recall is high but accuracy collapses to ~50%.  The floor of 0.25
    balances both metrics while still meeting the PRD criterion.
    """
    probs          = model.predict_proba(X_val)[:, 1]
    best_threshold = 0.50
    best_f1        = 0.0
    THRESHOLD_FLOOR = 0.25

    for t in np.arange(0.50, THRESHOLD_FLOOR - 0.01, -0.01):
        preds = (probs >= t).astype(int)
        rec   = recall_score(y_val, preds, zero_division=0)
        acc   = accuracy_score(y_val, preds)
        tp    = int(((preds == 1) & (y_val == 1)).sum())
        fp    = int(((preds == 1) & (y_val == 0)).sum())
        prec  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1    = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


        if rec >= min_recall and acc >= 0.60 and f1 > best_f1:
            best_f1        = f1
            best_threshold = round(float(t), 2)


    if best_f1 == 0.0:
        for t in np.arange(0.50, THRESHOLD_FLOOR - 0.01, -0.01):
            preds = (probs >= t).astype(int)
            rec   = recall_score(y_val, preds, zero_division=0)
            tp    = int(((preds == 1) & (y_val == 1)).sum())
            fp    = int(((preds == 1) & (y_val == 0)).sum())
            prec  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            f1    = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            if rec >= min_recall and f1 > best_f1:
                best_f1        = f1
                best_threshold = round(float(t), 2)

    return best_threshold


# ---------------------------------------------------------------------------
def train_random_forest(X_train, y_train) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=500,
        random_state=RANDOM_STATE,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def train_gradient_boosting(X_train, y_train) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_depth=6,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    return model


# ---------------------------------------------------------------------------
def evaluate_model(model, X_test, y_test, model_name: str = "Model",
                   threshold: float = 0.5):
    """Evaluate and print metrics at a given decision threshold."""
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred       = (y_pred_proba >= threshold).astype(int)

    acc = accuracy_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_pred_proba) if len(np.unique(y_test)) > 1 else 0.0

    print(f"\n{model_name} @ threshold={threshold:.2f}")
    print("=" * 50)
    print(f"Accuracy : {acc:.4f}")
    print(f"Recall   : {rec:.4f}  <- PRD requires > 0.70")
    print(f"ROC-AUC  : {auc:.4f}")

    status = "PASSES" if rec >= 0.70 else "FAILS"
    print(f"PRD Acceptance: {status} (recall {rec:.2%} vs 70% target)")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    return acc, rec, auc


# ---------------------------------------------------------------------------
def show_feature_importance(model, feature_names, top_n: int = 10):
    if not hasattr(model, "feature_importances_"):
        return
    importances = model.feature_importances_
    sorted_idx  = np.argsort(importances)[::-1]
    print(f"\nTop {top_n} Feature Importances")
    print("=" * 50)
    for idx in sorted_idx[:top_n]:
        print(f"  {feature_names[idx]:<28} : {importances[idx]:.4f}")


# ---------------------------------------------------------------------------
def main():
    # 1. Load
    df = load_data()
    print(f"\nTarget distribution:\n{df['Left_Company'].value_counts()}")
    leave_rate = df["Left_Company"].mean() * 100
    print(f"Leave rate: {leave_rate:.1f}%")

    # 2. Preprocess
    df = preprocess_data(df)
    print(f"After preprocessing: {df.shape}")

    X = df.drop(columns=["Left_Company"])
    y = df["Left_Company"].astype(int)

    print(f"\nFeatures ({X.shape[1]}): {X.columns.tolist()}")

    # 3. Train/val/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    # Hold out a validation slice for threshold tuning
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=RANDOM_STATE, stratify=y_train
    )
    print(f"\nTrain: {X_tr.shape}  Val: {X_val.shape}  Test: {X_test.shape}")

    # 4. Train both models
    print("\nTraining Random Forest ...")
    rf_model = train_random_forest(X_tr, y_tr)

    print("Training Gradient Boosting ...")
    gb_model = train_gradient_boosting(X_tr, y_tr)

    # 5. Find recall-optimised thresholds on validation set
    print("\nTuning decision thresholds for >=70% recall ...")
    rf_threshold = find_best_threshold(rf_model, X_val, y_val, min_recall=0.70)
    gb_threshold = find_best_threshold(gb_model, X_val, y_val, min_recall=0.70)
    print(f"  RF threshold : {rf_threshold}")
    print(f"  GB threshold : {gb_threshold}")


    rf_acc, rf_rec, rf_auc = evaluate_model(
        rf_model, X_test, y_test, "Random Forest", rf_threshold
    )
    gb_acc, gb_rec, gb_auc = evaluate_model(
        gb_model, X_test, y_test, "Gradient Boosting", gb_threshold
    )

    
    if rf_rec >= gb_rec:
        best_model_name = "Random Forest"
        best_rec        = rf_rec
        best_acc        = rf_acc
    else:
        best_model_name = "Gradient Boosting"
        best_rec        = gb_rec
        best_acc        = gb_acc

    show_feature_importance(rf_model, X.columns.tolist())

    prd_met = best_rec >= 0.70
    print(f"\nBest Model: {best_model_name}")
    print(f"  Recall   : {best_rec:.2%}  {'PRD MET' if prd_met else 'Below 70% -- check data'}")
    print(f"  Accuracy : {best_acc:.2%}")

    # 8. Save artefacts
    print("\nSaving models ...")
    joblib.dump(rf_model,           os.path.join(MODEL_FOLDER, "random_forest_model.joblib"))
    joblib.dump(gb_model,           os.path.join(MODEL_FOLDER, "gradient_boosting_model.joblib"))
    joblib.dump(X.columns.tolist(), os.path.join(MODEL_FOLDER, "feature_names.joblib"))

    metadata = {
        "best_model"     : best_model_name,
        "rf_accuracy"    : rf_acc,
        "rf_recall"      : rf_rec,
        "rf_threshold"   : rf_threshold,
        "gb_accuracy"    : gb_acc,
        "gb_recall"      : gb_rec,
        "gb_threshold"   : gb_threshold,
        "feature_count"  : X.shape[1],
        "training_date"  : pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "prd_target_met" : prd_met,
    }
    joblib.dump(metadata, os.path.join(MODEL_FOLDER, "metadata.joblib"))

    print("  random_forest_model.joblib   saved")
    print("  gradient_boosting_model.joblib saved")
    print("  feature_names.joblib         saved")
    print("  metadata.joblib              saved")
    print(f"\nPRD Acceptance: {'PASS' if prd_met else 'FAIL'} -- "
          f"Recall {best_rec:.2%} (target > 70%)")


if __name__ == "__main__":
    main()