# ====================================================
# Phase 5 — FastAPI Service
# Tendworks Private Limited
# PRD §4.1  POST /api/v1/predict-risk
# PRD §4.2  POST /api/v1/generate-report
# ====================================================
# Run:  uvicorn api:app --reload --port 8000
# ====================================================

import os
import joblib
import requests
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from dotenv import load_dotenv

load_dotenv()

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_FOLDER  = os.path.join(SCRIPT_DIR, "models")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# ------------------------------------------------------------------
# Load models at startup (once)
# ------------------------------------------------------------------
try:
    _rf_model      = joblib.load(os.path.join(MODEL_FOLDER, "random_forest_model.joblib"))
    _gb_model      = joblib.load(os.path.join(MODEL_FOLDER, "gradient_boosting_model.joblib"))
    _feature_names = joblib.load(os.path.join(MODEL_FOLDER, "feature_names.joblib"))
    _metadata      = joblib.load(os.path.join(MODEL_FOLDER, "metadata.joblib"))
    # Select best model by recall (PRD acceptance criterion)
    rf_rec = _metadata.get("rf_recall", 0)
    gb_rec = _metadata.get("gb_recall", 0)
    _active_model  = _rf_model if rf_rec >= gb_rec else _gb_model
except Exception as e:
    raise RuntimeError(f"Could not load models — run model.py first.\n{e}")

# ------------------------------------------------------------------
# FastAPI app
# ------------------------------------------------------------------
app = FastAPI(
    title="Workforce Analytics API — Tendworks",
    description="Attrition risk prediction and AI-generated workforce insights.",
    version="1.0.0",
)

# ------------------------------------------------------------------
# Pydantic schemas  (PRD §4.1 contract)
# ------------------------------------------------------------------

class EmployeeInput(BaseModel):
    emp_id:             str
    dept:               Optional[str]  = "Unknown"
    age:                Optional[float] = 30
    tenure_months:      Optional[float] = 24
    last_hike_percent:  Optional[float] = 10
    performance_score:  Optional[float] = 3
    salary:             Optional[float] = None
    overtime_hours:     Optional[float] = 20
    years_since_promotion: Optional[float] = 2


class PredictRequest(BaseModel):
    employees: List[EmployeeInput]


class EmployeeRisk(BaseModel):
    emp_id:      str
    risk_score:  float
    risk_label:  str
    top_factors: List[str]


class PredictResponse(BaseModel):
    results: List[EmployeeRisk]


class ReportRequest(BaseModel):
    department_risks: dict   # e.g. {"Sales": 0.15, "IT": 0.02}


class ReportResponse(BaseModel):
    summary: str


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
DEPT_MAP = {
    "Sales": 1, "IT": 2, "HR": 3,
    "Finance": 4, "Engineering": 5, "Design": 6, "Unknown": 0,
}

DEPT_SALARY_MIDPOINTS = {
    "HR": 550_000, "Sales": 750_000, "IT": 950_000,
    "Engineering": 1_300_000, "Design": 900_000, "Finance": 1_150_000, "Unknown": 800_000,
}


def _build_feature_row(emp: EmployeeInput) -> dict:
    """Convert API input schema to the feature vector expected by the model."""
    dept_code = DEPT_MAP.get(emp.dept, 0)
    salary    = emp.salary or DEPT_SALARY_MIDPOINTS.get(emp.dept, 800_000)

    row = {
        "Age":                  emp.age,
        "Department":           dept_code,
        "Salary":               salary,
        "Overtime_Hours":       emp.overtime_hours,
        "Years_Since_Promotion": emp.years_since_promotion,
    }
    # Fill any feature the model expects that isn't in the input with 0
    for feat in _feature_names:
        if feat not in row:
            row[feat] = 0

    return {k: row[k] for k in _feature_names}


def _get_top_factors(prob: float, emp: EmployeeInput) -> List[str]:
    """
    Return human-readable top risk factors using RF feature importances
    and the employee's actual values (lightweight SHAP proxy).
    """
    dept_mid    = DEPT_SALARY_MIDPOINTS.get(emp.dept, 800_000)
    salary      = emp.salary or dept_mid
    importances = _rf_model.feature_importances_
    feat_imp    = dict(zip(_feature_names, importances))

    factors = []

    if emp.years_since_promotion and emp.years_since_promotion > 3:
        factors.append(
            f"No promotion in {emp.years_since_promotion:.1f} years"
            f" (importance: {feat_imp.get('Years_Since_Promotion', 0):.2f})"
        )
    if salary < 0.85 * dept_mid:
        pct_below = (1 - salary / dept_mid) * 100
        factors.append(
            f"Salary {pct_below:.0f}% below {emp.dept} dept average"
        )
    if emp.overtime_hours and emp.overtime_hours > 40:
        factors.append(
            f"High overtime: {emp.overtime_hours:.0f} hrs/month"
        )
    if emp.performance_score and emp.performance_score >= 4:
        factors.append("High performer — elevated market demand risk")

    if not factors:
        # Fall back to top model features
        sorted_feats = sorted(feat_imp.items(), key=lambda x: x[1], reverse=True)
        factors = [f"{k} (importance {v:.2f})" for k, v in sorted_feats[:3]]

    return factors[:3]


def _risk_label(score: float) -> str:
    if score >= 0.85:
        return "CRITICAL"
    if score >= 0.70:
        return "HIGH"
    if score >= 0.40:
        return "MEDIUM"
    return "LOW"


# ------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model" : _metadata.get("best_model"),
        "recall": _metadata.get("rf_recall") or _metadata.get("gb_recall"),
    }


@app.post("/api/v1/predict-risk", response_model=PredictResponse)
def predict_risk(request: PredictRequest):
    """
    PRD §4.1 — Accept a list of employee records, return risk scores,
    labels, and top contributing factors.
    """
    if not request.employees:
        raise HTTPException(status_code=400, detail="employees list is empty.")

    rows = [_build_feature_row(emp) for emp in request.employees]
    X    = pd.DataFrame(rows)[_feature_names]
    X    = X.fillna(X.median(numeric_only=True))

    probabilities = _active_model.predict_proba(X)[:, 1]

    results = []
    for emp, prob in zip(request.employees, probabilities):
        results.append(EmployeeRisk(
            emp_id      = emp.emp_id,
            risk_score  = round(float(prob), 4),
            risk_label  = _risk_label(prob),
            top_factors = _get_top_factors(prob, emp),
        ))

    return PredictResponse(results=results)


@app.post("/api/v1/generate-report", response_model=ReportResponse)
def generate_report(request: ReportRequest):
    """
    PRD §4.2 — Accept aggregated dept risk metrics, return a Gemini-generated
    narrative summary.
    """
    if not request.department_risks:
        raise HTTPException(status_code=400, detail="department_risks cannot be empty.")

    dept_lines = "\n".join(
        f"  - {dept}: {risk:.1%} average attrition risk"
        for dept, risk in sorted(request.department_risks.items(),
                                 key=lambda x: x[1], reverse=True)
    )

    if not GEMINI_API_KEY:
        # Deterministic fallback when no API key is configured
        highest_dept = max(request.department_risks, key=request.department_risks.get)
        highest_risk = request.department_risks[highest_dept]
        summary = (
            f"Attention required in the {highest_dept} department where attrition risk "
            f"stands at {highest_risk:.1%}. "
            "Immediate HR intervention is recommended. "
            "(Configure GEMINI_API_KEY for AI-generated narratives.)"
        )
        return ReportResponse(summary=summary)

    prompt = (
        "HR analytics AI. Write 2-3 sentences for the CHRO. "
        "Name the highest-risk department, one key driver, and one concrete action.\n"
        f"Department risks: {dept_lines}"
    )
    base_url = "https://generativelanguage.googleapis.com/v1beta/models"
    # Priority: 2.5-flash-preview is fastest and most capable on free tier
    # 2.0-flash and 2.0-flash-lite are fallbacks
    models = [
        "gemini-2.5-flash-preview-04-17",
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
    ]

    for model_name in models:
        try:
            resp = requests.post(
                f"{base_url}/{model_name}:generateContent?key={GEMINI_API_KEY}",
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "maxOutputTokens": 200,
                        "temperature":     0.3,
                    },
                },
                headers={"Content-Type": "application/json"},
                timeout=12,
            )
            if resp.status_code == 200:
                text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                return ReportResponse(summary=text.strip())
            if resp.status_code == 404:
                continue    # model not available — try next
            if resp.status_code == 429:
                continue    # quota hit — try next model
            raise HTTPException(
                status_code=502,
                detail=f"Gemini API error {resp.status_code}: {resp.text[:200]}",
            )
        except requests.exceptions.Timeout:
            continue        # fast timeout — try next model
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    # All models failed — return rule-based fallback instead of error
    highest_dept = max(request.department_risks, key=request.department_risks.get)
    highest_risk = request.department_risks[highest_dept]
    fallback = (
        f"Attention required in {highest_dept} where attrition risk stands at "
        f"{highest_risk:.1%} — the highest across all departments. "
        "Immediate HR intervention is recommended: schedule retention interviews "
        "and review compensation benchmarks for this team."
    )
    return ReportResponse(summary=fallback)