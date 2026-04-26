

import numpy as np
import pandas as pd
import random
from datetime import datetime, timedelta
import os

np.random.seed(42)
random.seed(42)

N = 1000
DEPARTMENTS = ["Sales", "IT", "HR", "Finance", "Engineering", "Design"]

DEPT_SALARY_RANGES = {
    "HR":          (300_000,   800_000),
    "Sales":       (300_000, 1_200_000),
    "IT":          (400_000, 1_500_000),
    "Engineering": (600_000, 2_000_000),
    "Design":      (400_000, 1_400_000),
    "Finance":     (500_000, 1_800_000),
}

# Overtime (monthly hours)
DEPT_OVERTIME_PARAMS = {
    "HR":          (15, 10),
    "Sales":       (35, 18),
    "IT":          (25, 15),
    "Engineering": (40, 20),
    "Design":      (20, 12),
    "Finance":     (22, 14),
}


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "dataset")
OUTPUT_FILE = os.path.join(DATASET_DIR, "synthetic_hr_dataset.csv")


def random_date_within_years(years_back: int = 8) -> str:
    """Returns a random date from today back to 'years_back' years (YYYY-MM-DD)."""
    total_days = years_back * 365
    days_ago = np.random.randint(0, total_days + 1)
    return (datetime.today() - timedelta(days=int(days_ago))).date().isoformat()


def generate_employee_id(i: int) -> str:
    return f"EMP{1000 + i}"


def normal_age() -> int:
    """Age biased towards 22-40 (realistic workforce distribution)."""
    return int(np.clip(np.random.normal(loc=30, scale=8), 18, 60))


def salary_for_department(dept: str) -> int:
    """Triangular distribution — most values near the midpoint."""
    lo, hi = DEPT_SALARY_RANGES[dept]
    mid = (lo + hi) / 2
    return int(np.random.triangular(lo, mid, hi))


def overtime_for_department(dept: str) -> int:
    """Normal distribution clipped to 0-80 hrs/month."""
    mean, std = DEPT_OVERTIME_PARAMS[dept]
    return int(np.clip(np.random.normal(mean, std), 0, 80))


def attrition_probability(age: int, dept: str, salary: int,
                           overtime_hours: int, last_promo_date: str) -> float:

    p = 0.06  # base 6 %

    promo_date = datetime.strptime(last_promo_date, "%Y-%m-%d").date()
    years_since_promo = (datetime.today().date() - promo_date).days / 365.0

    sal_min, sal_max = DEPT_SALARY_RANGES[dept]
    mid_salary = (sal_min + sal_max) / 2

    # 1) Overtime
    if overtime_hours > 55:
        p += 0.30
    elif overtime_hours > 40:
        p += 0.20
    elif overtime_hours > 30:
        p += 0.10

    # 2) Salary relative to dept midpoint
    if salary < 0.75 * mid_salary:
        p += 0.22
    elif salary < 0.90 * mid_salary:
        p += 0.12

    # 3) Promotion staleness
    if years_since_promo > 5:
        p += 0.28
    elif years_since_promo > 3:
        p += 0.16
    elif years_since_promo > 2:
        p += 0.08

    # 4) Young + no promotion
    if age < 28 and years_since_promo > 3:
        p += 0.10

    # 5) High-churn industries
    if dept in ["Sales", "IT"]:
        p += 0.03

    # 6) High salary slightly protective
    if salary > 1.15 * mid_salary:
        p -= 0.06

    return float(np.clip(p, 0.01, 0.95))


def main():
    os.makedirs(DATASET_DIR, exist_ok=True)

    rows = []
    for i in range(1, N + 1):
        emp_id       = generate_employee_id(i)
        dept         = random.choice(DEPARTMENTS)
        age          = normal_age()
        salary       = salary_for_department(dept)
        overtime     = overtime_for_department(dept)
        promo_date   = random_date_within_years(years_back=8)

        prob_leave   = attrition_probability(age, dept, salary, overtime, promo_date)
        left_company = int(np.random.rand() < prob_leave)

        rows.append({
            "Emp_ID":               emp_id,
            "Age":                  age,
            "Department":           dept,
            "Salary":               salary,
            "Last_Promotion_Date":  promo_date,   # YYYY-MM-DD string
            "Overtime_Hours":       overtime,
            "Left_Company":         left_company,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_FILE, index=False)

    leave_rate = df["Left_Company"].mean() * 100
    print("✅ Phase 1 Dataset generated successfully!")
    print(f"   Saved : {OUTPUT_FILE}")
    print(f"   Rows  : {len(df)}")
    print(f"   Leave rate: {leave_rate:.2f}%")
    print("\n--- Sample (first 10 rows) ---")
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()