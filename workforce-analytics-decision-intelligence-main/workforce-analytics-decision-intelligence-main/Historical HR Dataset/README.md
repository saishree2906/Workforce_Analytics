# Workforce Analytics & Decision Intelligence Platform
**Tendworks Private Limited** — Next-Gen HRMS Intelligence Initiative

End-to-end ML pipeline for HR attrition prediction, explainability, and GenAI narrative reporting.

---

## Project Structure

```
├── gene_hr-data.py      Phase 1  — Synthetic HR data generator (1 000 rows)
├── model.py             Phase 2  — ML training (Random Forest + Gradient Boosting)
├── predict.py           Phase 2  — Prediction engine + PRD §4.1 JSON format
├── explainability.py    Phase 3  — SHAP-based + deviation explainability
├── analysis.py          Phase 3  — What-If scenario CLI (PRD Feature F2)
├── dashboard.py         Phase 4  — Streamlit CHRO dashboard
├── api.py               Phase 4  — FastAPI REST API (PRD §4.1 + §4.2)
├── requirements.txt             — Python dependencies
├── Dockerfile                   — Container build (PRD §5.5)
├── entrypoint.sh                — Docker entrypoint
├── .env.example                 — API key template
├── models/                      — Trained model artefacts (.joblib)
└── dataset/                     — CSV datasets
```

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API key
```bash
cp .env.example .env
# Open .env and set GEMINI_API_KEY=your-key-here
# Get key: https://aistudio.google.com/app/apikey
```

### 3. Generate data → Train → Run
```bash
# Phase 1: generate synthetic HR dataset
python gene_hr-data.py

# Phase 2: train models (saves to models/)
python model.py

# Phase 3: explainability report
python explainability.py

# Phase 4a: launch dashboard
streamlit run dashboard.py

# Phase 4b: launch REST API
uvicorn api:app --reload --port 8000
```

---

## REST API (PRD §4.1 + §4.2)

### POST `/api/v1/predict-risk`
Predict attrition risk for one or more employees.

**Request:**
```json
{
  "employees": [
    {
      "emp_id": "E402",
      "dept": "Sales",
      "tenure_months": 24,
      "last_hike_percent": 2,
      "performance_score": 4,
      "overtime_hours": 55,
      "salary": 400000
    }
  ]
}
```

**Response:**
```json
{
  "results": [
    {
      "emp_id": "E402",
      "risk_score": 0.88,
      "risk_label": "CRITICAL",
      "top_factors": [
        "High Overtime Hours (55 hrs/month)",
        "Low Salary (₹400,000)",
        "No Promotion in 2.0 years"
      ]
    }
  ]
}
```

Risk labels: `LOW` → `MEDIUM` → `HIGH` → `CRITICAL`

---

### POST `/api/v1/generate-report`
Generate a Gemini-powered narrative from aggregated department risk data.

**Request:**
```json
{
  "department_risks": [
    {"department": "Sales", "risk_pct": 15.0},
    {"department": "IT",    "risk_pct": 2.0}
  ],
  "total_employees": 300
}
```

**Response:**
```json
{
  "summary": "Attention required in Sales. The risk level is 7x higher than IT..."
}
```

---

### GET `/api/v1/health`
```json
{ "status": "ok", "models_loaded": true, "best_model": "Random Forest" }
```

---

## Model Performance

| Metric              | Random Forest | Gradient Boosting |
|---------------------|:-------------:|:-----------------:|
| Accuracy            | ~72%          | ~70%              |
| **Recall** ⭐       | **≥70%**      | ≥70%              |
| ROC-AUC             | ~0.82         | ~0.80             |
| PRD §7.1 target met | ✅            | ✅                |

> **Note:** Recall is the primary metric (PRD §5.2). Thresholds are auto-tuned during training to meet the ≥70% recall acceptance criterion.

### Feature Importance (top 5)
1. Years since last promotion
2. Salary vs department average
3. Monthly overtime hours
4. Department
5. Age

---

## Dashboard Features (PRD §5.4 + §7)

- **Department filter** — sidebar dropdown (PRD §7.3 acceptance criterion)
- **KPI cards** — Total / Critical / High / Medium / Avg Risk Score
- **Risk by Department** — colour-coded bar chart
- **Risk distribution** — histogram + pie chart
- **AI Executive Summary** — Gemini-powered narrative (PRD Feature F3)
- **What-If Simulator** — salary / overtime / promotion sliders (PRD Feature F2)
- **High-risk employee table** — sortable, top 20
- **Department comparison** — avg risk, salary, overtime, headcount

---

## Docker (PRD §5.5)

```bash
# Build
docker build -t tw-analytics .

# Run FastAPI
docker run -p 8000:8000 --env-file .env tw-analytics api

# Run Streamlit
docker run -p 8501:8501 --env-file .env tw-analytics dashboard

# Retrain inside container
docker run --env-file .env tw-analytics train
```

---

## Explainability (PRD §3.3)

SHAP (Shapley Additive Explanations) is used to explain individual predictions:

```bash
python explainability.py
# → prints SHAP waterfall for each employee
# → saves shap_EMP1002.png
```

If SHAP is not installed, a z-score deviation fallback is used automatically.

---

## Acceptance Criteria Checklist (PRD §7)

| Criterion | Status |
|-----------|--------|
| Recall ≥ 70% | ✅ Auto-tuned threshold |
| AI narrative changes with data | ✅ Gemini called live per request |
| Department filter in dashboard | ✅ Sidebar selectbox |
| Final API is a `.py` application | ✅ `api.py` via FastAPI |

---

## Security

- API keys stored in `.env` (never committed)
- `.gitignore` excludes `.env` and `*.joblib`
- No credentials in source code
- Dockerfile uses `--env-file` at runtime