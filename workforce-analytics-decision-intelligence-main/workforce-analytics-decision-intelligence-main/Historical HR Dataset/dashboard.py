# -------------------------------------------------------
# Phase 4: CHRO Dashboard — Streamlit + Plotly + Gemini
# Tendworks Pvt Ltd — Workforce Analytics
# -------------------------------------------------------

import os
import json
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib
import requests

from dotenv import load_dotenv

load_dotenv()

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_FOLDER = os.path.join(BASE_DIR, "models")
DATASET_FILE = os.path.join(BASE_DIR, "dataset", "synthetic_hr_dataset.csv")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

st.set_page_config(
    page_title="CHRO Dashboard — Tendworks",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
[data-testid="stMetricDelta"] { font-size: 0.78rem; }
[data-testid="stPlotlyChart"] { padding: 0; }
.sidebar .stSelectbox label { font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Loaders (cached)
# ------------------------------------------------------------------

@st.cache_resource
def load_models():
    try:
        rf_model      = joblib.load(os.path.join(MODEL_FOLDER, "random_forest_model.joblib"))
        gb_model      = joblib.load(os.path.join(MODEL_FOLDER, "gradient_boosting_model.joblib"))
        feature_names = joblib.load(os.path.join(MODEL_FOLDER, "feature_names.joblib"))
        metadata      = joblib.load(os.path.join(MODEL_FOLDER, "metadata.joblib"))
        return rf_model, gb_model, feature_names, metadata
    except Exception as e:
        st.error(f"❌ Could not load models: {e}\nRun model.py first.")
        return None, None, None, None


@st.cache_data
def load_employee_data():
    try:
        return pd.read_csv(DATASET_FILE)
    except Exception as e:
        st.error(f"❌ Could not load dataset: {e}")
        return None


# ------------------------------------------------------------------
# Preprocessing (mirrors model.py exactly)
# ------------------------------------------------------------------

def preprocess_for_prediction(df: pd.DataFrame, feature_names: list) -> pd.DataFrame:
    df = df.copy()

    dept_map = {"Sales": 1, "IT": 2, "HR": 3, "Finance": 4, "Engineering": 5, "Design": 6}
    if "Department" in df.columns:
        df["Department"] = df["Department"].map(dept_map).fillna(0).astype(int)

    if "Last_Promotion_Date" in df.columns:
        df["Last_Promotion_Date"] = pd.to_datetime(df["Last_Promotion_Date"], errors="coerce")
        df["Last_Promotion_Date"] = df["Last_Promotion_Date"].fillna(pd.Timestamp.today())
        df["Years_Since_Promotion"] = (
            (pd.Timestamp.today() - df["Last_Promotion_Date"]).dt.days / 365.0
        )
        df.drop(columns=["Last_Promotion_Date"], inplace=True)

    drop_cols = ["Emp_ID", "Employee ID", "Left_Company", "Attrition"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    for feat in feature_names:
        if feat not in df.columns:
            df[feat] = 0

    df = df[feature_names]
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    return df


def get_predictions(employees_df: pd.DataFrame, model, feature_names: list,
                    threshold: float = 0.5) -> pd.DataFrame:
    X             = preprocess_for_prediction(employees_df, feature_names)
    probabilities = model.predict_proba(X)[:, 1]
    predictions   = (probabilities >= threshold).astype(int)

    results = employees_df.copy().reset_index(drop=True)
    results["Attrition_Risk_Score"] = probabilities
    results["Attrition_Prediction"] = predictions
    results["Risk_Level"] = pd.cut(
        probabilities,
        bins  =[-np.inf, 0.40, 0.70, 0.85, np.inf],
        labels=["LOW", "MEDIUM", "HIGH", "CRITICAL"],
    )
    return results


# ------------------------------------------------------------------
# Gemini API
# ------------------------------------------------------------------

def call_gemini_api(prompt: str) -> str:
    """
    Try Gemini models in order. Fast timeout (12s) so the UI never hangs.
    No @st.cache_data here — caching is handled by session_state in main().
    """
    if not GEMINI_API_KEY:
        return "⚠️ Add GEMINI_API_KEY to your .env file to enable AI narratives."

    import time

    # Priority order — 2.5-flash-preview has highest free RPM (10 RPM, 250 RPD)
    # 2.0-flash-lite is lightest and fastest fallback
    models_to_try = [
        "gemini-2.5-flash-preview-04-17",
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
    ]
    base_url = "https://generativelanguage.googleapis.com/v1beta/models"

    for model_name in models_to_try:
        url = f"{base_url}/{model_name}:generateContent"
        for attempt in range(2):      # max 2 attempts per model — keeps total wait short
            try:
                response = requests.post(
                    f"{url}?key={GEMINI_API_KEY}",
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {
                            "maxOutputTokens": 200,
                            "temperature":     0.3,
                        },
                    },
                    headers={"Content-Type": "application/json"},
                    timeout=12,       # never block UI for more than 12s per attempt
                )

                if response.status_code == 200:
                    return response.json()["candidates"][0]["content"]["parts"][0]["text"].strip()

                if response.status_code == 404:
                    break             # model not available — try next

                if response.status_code == 429:
                    if attempt == 0:
                        time.sleep(8) # single short wait then retry once
                        continue
                    break             # still 429 after wait — move to next model

                # Any other HTTP error
                break

            except requests.exceptions.Timeout:
                break                 # don't retry on timeout — move to next model
            except Exception:
                break

    # All models failed — return None so caller uses local fallback
    return None


def _local_narrative(summary_data: dict) -> str:
    """
    Rule-based summary generated entirely locally — no API call.
    Used when Gemini is unavailable or quota is exhausted.
    """
    total      = summary_data["total"]
    critical   = summary_data["critical"]
    high       = summary_data["high_risk"]
    avg_risk   = summary_data["avg_risk"]
    dept_lines = summary_data["dept_summary"]

    # Parse highest-risk dept from dept_summary string
    top_dept = "an unidentified department"
    top_risk = 0.0
    for line in dept_lines.split("\n"):
        if "avg" in line:
            try:
                dept  = line.split(":")[0].replace("-","").strip()
                risk  = float(line.split("avg")[1].split("%")[0].strip()) / 100
                if risk > top_risk:
                    top_risk = risk
                    top_dept = dept
            except Exception:
                pass

    at_risk_pct = (critical + high) / total * 100 if total > 0 else 0

    if at_risk_pct > 25:
        urgency = "requires immediate executive attention"
    elif at_risk_pct > 10:
        urgency = "warrants proactive HR intervention"
    else:
        urgency = "is within manageable range but should be monitored"

    return (
        f"The current workforce attrition outlook {urgency}, "
        f"with {critical} employees at critical risk and {high} at high risk "
        f"({at_risk_pct:.1f}% of total headcount). "
        f"{top_dept.strip()} shows the highest average attrition probability at {top_risk:.0%}, "
        f"driven primarily by overtime load, salary gaps, and promotion staleness. "
        f"Recommended action: schedule targeted retention interviews for all HIGH and CRITICAL "
        f"employees in {top_dept.strip()} within the next 30 days and review compensation benchmarks."
    )


def generate_risk_narrative(summary_data: dict) -> tuple[str, bool]:
    """
    Returns (narrative_text, used_api).
    Tries Gemini first; falls back to local rule-based summary if API fails.
    """
    prompt = (
        "HR analytics AI. Write 2-3 sentences for the CHRO. "
        "Name the highest-risk department, one key driver, and one concrete action.\n"
        f"Employees: {summary_data['total']}. "
        f"Critical: {summary_data['critical']} ({summary_data['critical_pct']:.0f}%). "
        f"High: {summary_data['high_risk']} ({summary_data['high_risk_pct']:.0f}%). "
        f"Avg risk: {summary_data['avg_risk']:.0%}. "
        f"Depts: {summary_data['dept_summary']}"
    )
    result = call_gemini_api(prompt)
    if result:
        return result, True
    # API failed — use local fallback instantly
    return _local_narrative(summary_data), False


# ------------------------------------------------------------------
# STOCK-MARKET STYLE CANDLESTICK CHART
# ------------------------------------------------------------------

def _dept_ohlc(results: pd.DataFrame) -> pd.DataFrame:
    """Build OHLC statistics per department from risk scores."""
    grp   = results.groupby("Department")["Attrition_Risk_Score"]
    stats = pd.DataFrame({
        "low"    : grp.min(),
        "open"   : grp.quantile(0.25),
        "median" : grp.median(),
        "close"  : grp.quantile(0.75),
        "high"   : grp.max(),
        "avg"    : grp.mean(),
        "count"  : grp.count(),
        "high_ct": results[results["Risk_Level"].isin(["HIGH", "CRITICAL"])]
                   .groupby("Department")["Attrition_Risk_Score"].count(),
    }).reset_index()
    stats["high_ct"] = stats["high_ct"].fillna(0).astype(int)
    stats = stats.sort_values("avg", ascending=False).reset_index(drop=True)
    return stats


def render_dept_candlestick(results: pd.DataFrame) -> str:
    """
    Epoch-AI style multi-line benchmark chart.
    X-axis  = departments sorted by avg risk (highest → lowest, left → right)
    Y-axis  = Attrition Risk Score (0–100%)
    Lines   = one per metric: Max, Q3, Avg, Median, Q1, Min
    Dots    = every intersection, sized by importance
    Labels  = department name pinned at the rightmost point of Avg line
    Reference bands = LOW / MEDIUM / HIGH / CRITICAL zones (subtle)
    """
    stats = _dept_ohlc(results)
    # Sort highest risk LEFT (like a leaderboard — worst performers lead)
    stats = stats.sort_values("avg", ascending=False).reset_index(drop=True)
    depts = stats["Department"].tolist()

    # ------------------------------------------------------------------
    # Line definitions  (name, column, color, width, dash, marker_size)
    # ------------------------------------------------------------------
    lines = [
        ("Max Risk",    "high",   "#ef5350", 1.5, "dot",    7),
        ("Q3 (75th)",   "close",  "#ff7043", 2.0, "solid",  8),
        ("Avg Risk",    "avg",    "#ffffff", 2.5, "solid", 10),
        ("Median",      "median", "#42a5f5", 2.0, "solid",  8),
        ("Q1 (25th)",   "open",   "#26a69a", 2.0, "solid",  8),
        ("Min Risk",    "low",    "#66bb6a", 1.5, "dot",    7),
    ]

    fig = go.Figure()

    # ── Risk zone background bands (very subtle — like Epoch AI grid) ──
    for y0, y1, fill, label in [
        (0.85, 1.00, "rgba(183,28,28,0.08)",  "CRITICAL"),
        (0.70, 0.85, "rgba(239,83,80,0.08)",  "HIGH"),
        (0.40, 0.70, "rgba(255,193,7,0.05)",  "MEDIUM"),
        (0.00, 0.40, "rgba(38,166,154,0.05)", "LOW"),
    ]:
        fig.add_hrect(y0=y0, y1=y1, fillcolor=fill, line_width=0)
        # Zone label on left margin
        fig.add_annotation(
            x=-0.5, y=(y0 + y1) / 2,
            text=label, showarrow=False,
            font=dict(size=9, color="rgba(255,255,255,0.30)"),
            xanchor="left",
        )

    # ── 70 % alert threshold line ──
    fig.add_hline(
        y=0.70, line_dash="dash", line_color="rgba(239,83,80,0.6)", line_width=1,
        annotation_text="Alert 70%",
        annotation_font_size=10,
        annotation_font_color="rgba(239,83,80,0.8)",
        annotation_position="right",
    )

    # ── One Scatter trace per metric ──
    for name, col, color, lwidth, dash, msize in lines:
        y_vals = stats[col].tolist()
        is_avg = (col == "avg")

        # Endpoint label (dept name) shown only on the Avg line — right side
        # exactly like Epoch AI labels model names at the end of each line
        text_labels = [""] * len(depts)
        if is_avg:
            text_labels = [
                f"  {dept}  {val:.0%}"
                for dept, val in zip(depts, y_vals)
            ]

        fig.add_trace(go.Scatter(
            x=depts,
            y=y_vals,
            mode="lines+markers+text" if is_avg else "lines+markers",
            name=name,
            line=dict(color=color, width=lwidth, dash=dash),
            marker=dict(
                size=msize,
                color=color,
                symbol="circle",
                line=dict(color="#131722", width=1.5),
            ),
            text=text_labels,
            textposition="middle right",
            textfont=dict(size=10, color=color),
            hovertemplate=(
                f"<b>%{{x}}</b>  —  {name}<br>"
                "Risk: %{y:.1%}<extra></extra>"
            ),
        ))

    # ── Connecting vertical "range bar" between Min and Max per dept
    #    (thin semi-transparent line — like Epoch AI's uncertainty bands) ──
    for _, row in stats.iterrows():
        fig.add_shape(
            type="line",
            x0=row["Department"], x1=row["Department"],
            y0=row["low"],        y1=row["high"],
            line=dict(color="rgba(255,255,255,0.08)", width=8),
        )

    # ── Dept label annotations at x-axis (like Epoch AI x-axis labels) ──
    # Already shown via x-axis ticktext — nothing extra needed

    fig.update_layout(
        title=dict(
            text=(
                "Attrition Risk across Departments<br>"
                "<sup style='color:rgba(255,255,255,0.45); font-family:sans-serif'>"
                "Each line = one risk metric  |  Dots = department value  |  "
                "Labels = department name at Avg line"
                "</sup>"
            ),
            font=dict(size=17, color="#ffffff"),
            x=0,
        ),
        plot_bgcolor="#0e1117",
        paper_bgcolor="#0e1117",
        font=dict(color="#d1d4dc", family="'Inter', sans-serif", size=11),
        height=540,
        hovermode="x unified",
        showlegend=True,
        legend=dict(
            orientation="v",
            x=1.01, y=1,
            xanchor="left",
            bgcolor="rgba(0,0,0,0)",
            bordercolor="rgba(255,255,255,0.1)",
            borderwidth=1,
            font=dict(size=11),
        ),
        margin=dict(l=60, r=180, t=90, b=60),
        xaxis=dict(
            showgrid=True,
            gridcolor="rgba(255,255,255,0.07)",
            gridwidth=1,
            tickfont=dict(size=12, color="#d1d4dc"),
            title=dict(text="Department", font=dict(size=12, color="#888")),
            zeroline=False,
        ),
        yaxis=dict(
            tickformat=".0%",
            range=[-0.02, 1.10],
            gridcolor="rgba(255,255,255,0.07)",
            gridwidth=1,
            zerolinecolor="rgba(255,255,255,0.10)",
            title=dict(text="Attrition Risk Score", font=dict(size=12, color="#888")),
            tickfont=dict(size=11),
        ),
    )

    st.plotly_chart(fig, use_container_width=True)

    # Legend explainer row
    c1, c2, c3 = st.columns(3)
    c1.markdown("⬜ **White line** = Average risk per dept")
    c2.markdown("🔵 **Blue line** = Median risk")
    c3.markdown("🔴 **Red line** = Max / worst employee risk")

    dept_summary = "\n".join(
        f"  - {row['Department']}: avg {row['avg']:.1%} risk "
        f"(range {row['low']:.1%}–{row['high']:.1%}, {row['count']} employees, "
        f"{row['high_ct']} high/critical)"
        for _, row in stats.iterrows()
    )
    return dept_summary


# ------------------------------------------------------------------
# Per-Department Sparklines
# ------------------------------------------------------------------

def render_dept_sparklines(results: pd.DataFrame):
    depts  = sorted(results["Department"].unique())
    n_cols = min(3, len(depts))
    cols   = st.columns(n_cols)

    for i, dept in enumerate(depts):
        dept_df  = results[results["Department"] == dept].copy()
        dept_df  = dept_df.sort_values("Attrition_Risk_Score").reset_index(drop=True)
        avg_risk = dept_df["Attrition_Risk_Score"].mean()
        high_ct  = dept_df["Risk_Level"].isin(["HIGH", "CRITICAL"]).sum()
        color     = "#ef5350" if avg_risk >= 0.5 else "#26a69a"
        # Plotly does NOT support 8-digit hex (#rrggbbaa).
        # Convert to rgba() with 0.2 alpha instead.
        fill_rgba = "rgba(239,83,80,0.2)" if avg_risk >= 0.5 else "rgba(38,166,154,0.2)"

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=list(range(len(dept_df))),
            y=dept_df["Attrition_Risk_Score"],
            mode="lines",
            fill="tozeroy",
            line=dict(color=color, width=1.5),
            fillcolor=fill_rgba,
            hovertemplate="Employee rank %{x}: %{y:.1%}<extra></extra>",
        ))
        fig.add_hline(y=0.70, line_dash="dot", line_color="#ef5350", line_width=1)

        fig.update_layout(
            title=dict(
                text=(
                    f"<b>{dept}</b>  "
                    f"<span style='font-size:11px;color:{'#ef5350' if avg_risk>=0.5 else '#26a69a'}'>"
                    f"avg {avg_risk:.0%}</span>  "
                    f"<span style='font-size:10px;color:#888'>🔴 {high_ct} at risk</span>"
                ),
                font=dict(size=13), x=0,
            ),
            plot_bgcolor="#131722", paper_bgcolor="#1e222d",
            font=dict(color="#d1d4dc", size=9),
            height=160,
            margin=dict(l=30, r=10, t=40, b=20),
            showlegend=False,
            xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
            yaxis=dict(tickformat=".0%", range=[0, 1.05],
                       gridcolor="rgba(255,255,255,0.05)",
                       tickfont=dict(size=8)),
        )
        with cols[i % n_cols]:
            st.plotly_chart(fig, use_container_width=True)


# ------------------------------------------------------------------
# Other chart components
# ------------------------------------------------------------------

def render_risk_distribution(results: pd.DataFrame):
    """
    Glowing overlapping area chart — one filled trace per risk level,
    sorted LOW → CRITICAL so higher-risk areas are drawn on top.
    Matches the reference: dark navy bg, glowing lines, filled areas,
    crosshair hover, legend below.
    """
    # Draw LOW first so CRITICAL sits visually on top
    draw_order = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    color_map  = {
        "LOW":      ("#26a69a", "rgba(38,166,154,0.25)"),
        "MEDIUM":   ("#ffa726", "rgba(255,167,38,0.25)"),
        "HIGH":     ("#ef5350", "rgba(239,83,80,0.25)"),
        "CRITICAL": ("#b71c1c", "rgba(183,28,28,0.35)"),
    }

    # Build smooth KDE-style curve using histogram counts as y
    fig = go.Figure()

    for level in draw_order:
        data = results[results["Risk_Level"] == level]["Attrition_Risk_Score"]
        if len(data) == 0:
            continue

        line_color, fill_color = color_map[level]

        # Bin the data into 30 equal-width buckets across 0→1
        counts, bin_edges = np.histogram(data, bins=30, range=(0, 1))
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        fig.add_trace(go.Scatter(
            x=bin_centers,
            y=counts,
            mode="lines+markers",
            name=level,
            fill="tozeroy",
            line=dict(color=line_color, width=2.5, shape="spline", smoothing=0.8),
            fillcolor=fill_color,
            marker=dict(size=5, color=line_color,
                        line=dict(color="#0e1117", width=1)),
            hovertemplate=(
                f"<b>{level}</b><br>"
                "Risk Score: %{x:.0%}<br>"
                "Employees: %{y}<extra></extra>"
            ),
        ))

    # 70% alert line
    fig.add_vline(
        x=0.70, line_dash="dash",
        line_color="rgba(255,167,38,0.7)", line_width=1.5,
        annotation_text=" Alert 70%",
        annotation_font_color="rgba(255,167,38,0.9)",
        annotation_position="top right",
    )

    fig.update_layout(
        title=dict(text="Risk Score Distribution", font=dict(size=15, color="#ffffff"), x=0),
        height=400,
        plot_bgcolor="#0b1021",
        paper_bgcolor="#0b1021",
        font=dict(color="#c9d1d9", family="'Inter', sans-serif"),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#1e2235",
            bordercolor="rgba(255,255,255,0.15)",
            font=dict(size=12, color="#ffffff"),
        ),
        legend=dict(
            orientation="h",
            yanchor="top", y=-0.18,
            xanchor="center", x=0.5,
            font=dict(size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=50, r=20, t=50, b=60),
        xaxis=dict(
            title="Risk Score",
            tickformat=".0%",
            gridcolor="rgba(255,255,255,0.06)",
            gridwidth=1,
            zeroline=False,
            showspikes=True,
            spikecolor="rgba(255,255,255,0.3)",
            spikethickness=1,
            spikedash="dot",
        ),
        yaxis=dict(
            title="Employees",
            gridcolor="rgba(255,255,255,0.06)",
            gridwidth=1,
            zeroline=False,
        ),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_risk_pie(results: pd.DataFrame):
    """
    Donut chart with glowing segment colors and dark navy background.
    Kept as donut but styled to match the dark dashboard aesthetic.
    """
    risk_counts = results["Risk_Level"].value_counts()
    colors_map  = {
        "LOW":      "#26a69a",
        "MEDIUM":   "#ffa726",
        "HIGH":     "#ef5350",
        "CRITICAL": "#b71c1c",
    }
    ordered_labels = [l for l in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
                      if l in risk_counts.index]
    ordered_values = [risk_counts[l] for l in ordered_labels]
    ordered_colors = [colors_map[l] for l in ordered_labels]

    fig = go.Figure(data=[go.Pie(
        labels=ordered_labels,
        values=ordered_values,
        marker=dict(
            colors=ordered_colors,
            line=dict(color="#0b1021", width=3),  # gap between slices
        ),
        hole=0.50,
        textinfo="label+percent",
        textfont=dict(size=12, color="#ffffff"),
        insidetextorientation="radial",
        hovertemplate="<b>%{label}</b><br>Employees: %{value}<br>Share: %{percent}<extra></extra>",
        pull=[0.05 if l == "CRITICAL" else 0 for l in ordered_labels],
    )])

    # Centre annotation showing total
    total = len(results)
    fig.add_annotation(
        text=f"<b>{total}</b><br><span style='font-size:10px'>employees</span>",
        x=0.5, y=0.5,
        font=dict(size=16, color="#ffffff"),
        showarrow=False,
    )

    fig.update_layout(
        title=dict(text="Risk Level Breakdown", font=dict(size=15, color="#ffffff"), x=0),
        height=400,
        plot_bgcolor="#0b1021",
        paper_bgcolor="#0b1021",
        font=dict(color="#c9d1d9"),
        legend=dict(
            orientation="v",
            x=1.02, y=0.5,
            xanchor="left",
            font=dict(size=12),
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=20, r=120, t=50, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_high_risk_table(results: pd.DataFrame):
    at_risk = results[results["Risk_Level"].isin(["CRITICAL", "HIGH"])].sort_values(
        "Attrition_Risk_Score", ascending=False
    )
    if len(at_risk) == 0:
        st.success("✅ No high-risk employees detected!")
        return
    st.markdown(f"**{len(at_risk)} employees require immediate attention**")
    display_cols = [c for c in
                    ["Emp_ID", "Age", "Department", "Salary", "Overtime_Hours",
                     "Attrition_Risk_Score", "Risk_Level"]
                    if c in at_risk.columns]
    disp = at_risk[display_cols].head(20).copy()
    disp["Attrition_Risk_Score"] = disp["Attrition_Risk_Score"].map("{:.1%}".format)
    if "Salary" in disp.columns:
        disp["Salary"] = disp["Salary"].apply(
            lambda x: f"₹{x:,.0f}" if pd.notna(x) else "N/A"
        )
    st.dataframe(disp, use_container_width=True, hide_index=True)


def render_department_table(results: pd.DataFrame):
    dept_data = (
        results.groupby("Department")
        .agg(
            Count       =("Attrition_Risk_Score", "count"),
            Avg_Risk    =("Attrition_Risk_Score", "mean"),
            Max_Risk    =("Attrition_Risk_Score", "max"),
            Avg_Age     =("Age",            "mean"),
            Avg_Salary  =("Salary",         "mean"),
            Avg_Overtime=("Overtime_Hours", "mean"),
        )
        .reset_index()
        .sort_values("Avg_Risk", ascending=False)
    )
    dept_data["Avg_Risk"]     = dept_data["Avg_Risk"].map("{:.1%}".format)
    dept_data["Max_Risk"]     = dept_data["Max_Risk"].map("{:.1%}".format)
    dept_data["Avg_Salary"]   = dept_data["Avg_Salary"].apply(
        lambda x: f"₹{x/100_000:.1f}L" if pd.notna(x) else "N/A"
    )
    dept_data["Avg_Overtime"] = dept_data["Avg_Overtime"].map("{:.1f} hrs".format)
    dept_data["Avg_Age"]      = dept_data["Avg_Age"].map("{:.0f} yrs".format)
    st.dataframe(dept_data, use_container_width=True, hide_index=True)


# ------------------------------------------------------------------
# What-If Scenario UI
# ------------------------------------------------------------------

def render_what_if(employees_df: pd.DataFrame, model, feature_names: list,
                   threshold: float):
    st.subheader("🔮 What-If Scenario Simulation")
    st.caption("Adjust variables below to see how HR interventions change predicted attrition risk.")

    dept_options  = sorted(employees_df["Department"].unique().tolist())
    selected_dept = st.selectbox("Select Department for simulation",
                                 dept_options, key="wi_dept")

    dept_df = employees_df[employees_df["Department"] == selected_dept].copy()
    if len(dept_df) == 0:
        st.warning("No employees in selected department.")
        return

    col1, col2, col3 = st.columns(3)
    with col1:
        salary_pct = st.slider("Salary increase (%)", 0, 50, 0, step=5,
                               key="wi_salary",
                               help="Simulate a dept-wide salary raise")
    with col2:
        overtime_delta = st.slider("Overtime change (hrs/month)", -40, 20, 0, step=5,
                                   key="wi_ot",
                                   help="Negative = overtime reduction")
    with col3:
        promo_months = st.slider("Months since last promotion (override)", 0, 60, 0, step=6,
                                 key="wi_promo",
                                 help="0 = no change; set to recency of a planned promo cycle")

    if st.button("▶ Run Scenario", type="primary"):
        baseline = get_predictions(dept_df, model, feature_names, threshold)
        modified = dept_df.copy()

        if salary_pct > 0 and "Salary" in modified.columns:
            modified["Salary"] = modified["Salary"] * (1 + salary_pct / 100)
        if overtime_delta != 0 and "Overtime_Hours" in modified.columns:
            modified["Overtime_Hours"] = (modified["Overtime_Hours"] + overtime_delta).clip(lower=0)
        if promo_months > 0:
            modified["Last_Promotion_Date"] = (
                pd.Timestamp.today() - pd.Timedelta(days=promo_months * 30)
            ).strftime("%Y-%m-%d")

        scenario    = get_predictions(modified, model, feature_names, threshold)
        before_avg  = baseline["Attrition_Risk_Score"].mean()
        after_avg   = scenario["Attrition_Risk_Score"].mean()
        delta       = after_avg - before_avg

        r1, r2, r3 = st.columns(3)
        r1.metric("Before avg risk", f"{before_avg:.1%}")
        r2.metric("After avg risk",  f"{after_avg:.1%}",
                  delta=f"{delta:+.1%}", delta_color="inverse")
        r3.metric("Risk Δ (pp)",     f"{delta * 100:+.1f} pp", delta_color="inverse")

        # ── Scenario Impact: smooth filled area curves ──
        # X = employee rank (sorted by risk score), Y = risk score
        # Before = red area, After = teal area — matches reference image

        before_sorted = np.sort(baseline["Attrition_Risk_Score"].values)
        after_sorted  = np.sort(scenario["Attrition_Risk_Score"].values)
        x_axis        = np.linspace(0, 100, len(before_sorted))   # 0–100 percentile

        wi_fig = go.Figure()

        # 70% alert band fill
        wi_fig.add_hrect(
            y0=0.70, y1=1.05,
            fillcolor="rgba(255,167,38,0.05)",
            line_width=0,
        )

        # Before area
        wi_fig.add_trace(go.Scatter(
            x=x_axis,
            y=before_sorted,
            mode="lines",
            name="Before",
            fill="tozeroy",
            line=dict(color="#ef5350", width=2.5, shape="spline", smoothing=0.6),
            fillcolor="rgba(239,83,80,0.20)",
            hovertemplate="Employee %{x:.0f}th pct<br>Before: %{y:.1%}<extra></extra>",
        ))

        # After area
        wi_fig.add_trace(go.Scatter(
            x=x_axis,
            y=after_sorted,
            mode="lines",
            name="After",
            fill="tozeroy",
            line=dict(color="#26a69a", width=2.5, shape="spline", smoothing=0.6),
            fillcolor="rgba(38,166,154,0.20)",
            hovertemplate="Employee %{x:.0f}th pct<br>After: %{y:.1%}<extra></extra>",
        ))

        # Avg markers
        wi_fig.add_trace(go.Scatter(
            x=[50], y=[before_avg],
            mode="markers+text",
            marker=dict(size=12, color="#ef5350", symbol="diamond",
                        line=dict(color="white", width=1.5)),
            text=[f"  Avg {before_avg:.1%}"],
            textposition="middle right",
            textfont=dict(size=11, color="#ef5350"),
            name="Before Avg",
            showlegend=False,
            hovertemplate=f"Before avg: {before_avg:.1%}<extra></extra>",
        ))
        wi_fig.add_trace(go.Scatter(
            x=[50], y=[after_avg],
            mode="markers+text",
            marker=dict(size=12, color="#26a69a", symbol="diamond",
                        line=dict(color="white", width=1.5)),
            text=[f"  Avg {after_avg:.1%}"],
            textposition="middle right",
            textfont=dict(size=11, color="#26a69a"),
            name="After Avg",
            showlegend=False,
            hovertemplate=f"After avg: {after_avg:.1%}<extra></extra>",
        ))

        # 70% threshold line
        wi_fig.add_hline(
            y=0.70, line_dash="dash",
            line_color="rgba(255,167,38,0.8)", line_width=1.5,
            annotation_text=" Alert 70%",
            annotation_font_color="rgba(255,167,38,0.9)",
            annotation_position="top right",
        )

        wi_fig.update_layout(
            title=dict(
                text=f"Scenario Impact — {selected_dept}",
                font=dict(size=15, color="#ffffff"), x=0,
            ),
            height=380,
            plot_bgcolor="#0b1021",
            paper_bgcolor="#0b1021",
            font=dict(color="#c9d1d9", family="'Inter', sans-serif"),
            hovermode="x unified",
            hoverlabel=dict(
                bgcolor="#1e2235",
                bordercolor="rgba(255,255,255,0.15)",
                font=dict(size=12, color="#ffffff"),
            ),
            legend=dict(
                orientation="h",
                yanchor="top", y=-0.18,
                xanchor="center", x=0.5,
                font=dict(size=12),
                bgcolor="rgba(0,0,0,0)",
            ),
            margin=dict(l=50, r=20, t=50, b=60),
            xaxis=dict(
                title="Employee percentile (sorted by risk)",
                ticksuffix="%",
                gridcolor="rgba(255,255,255,0.06)",
                zeroline=False,
                showspikes=True,
                spikecolor="rgba(255,255,255,0.25)",
                spikethickness=1, spikedash="dot",
            ),
            yaxis=dict(
                title="Attrition Risk Score",
                tickformat=".0%",
                range=[0, 1.08],
                gridcolor="rgba(255,255,255,0.06)",
                zeroline=False,
            ),
        )
        st.plotly_chart(wi_fig, use_container_width=True)

        if delta < -0.01:
            st.success(f"✅ Intervention reduces {selected_dept} attrition risk by {abs(delta):.1%}")
        elif delta > 0.01:
            st.error(f"⚠️ Intervention increases risk by {delta:.1%} — reconsider")
        else:
            st.info("➡️ Negligible change in risk for this department")


# ------------------------------------------------------------------
# Main Dashboard
# ------------------------------------------------------------------

def main():
    rf_model, gb_model, feature_names, metadata = load_models()
    employees = load_employee_data()
    if rf_model is None or employees is None:
        st.stop()

    # Select active model from metadata (by recall — PRD KPI)
    if metadata["best_model"] == "Gradient Boosting":
        active_model = gb_model
        threshold    = metadata.get("gb_threshold", 0.5)
        model_label  = "Gradient Boosting"
        model_recall = metadata.get("gb_recall", "N/A")
        model_acc    = metadata.get("gb_accuracy", "N/A")
    else:
        active_model = rf_model
        threshold    = metadata.get("rf_threshold", 0.5)
        model_label  = "Random Forest"
        model_recall = metadata.get("rf_recall", "N/A")
        model_acc    = metadata.get("rf_accuracy", "N/A")

    all_results = get_predictions(employees, active_model, feature_names, threshold)

    # ── SIDEBAR ──
    with st.sidebar:
        st.header("⚙️ Filters")
        dept_options  = ["All Departments"] + sorted(employees["Department"].unique().tolist())
        selected_dept = st.selectbox("Filter by Department", dept_options, key="dept_filter")
        st.divider()
        acc_str = f"{model_acc:.1%}"    if isinstance(model_acc, float)    else str(model_acc)
        rec_str = f"{model_recall:.1%}" if isinstance(model_recall, float) else str(model_recall)
        st.caption(f"**Model**    : {model_label}")
        st.caption(f"**Accuracy** : {acc_str}")
        st.caption(f"**Recall**   : {rec_str}")
        st.caption(f"**Threshold**: {threshold:.2f}")
        st.caption(f"**Trained**  : {metadata.get('training_date', 'N/A')}")

    # Apply department filter
    results    = (all_results if selected_dept == "All Departments"
                  else all_results[all_results["Department"] == selected_dept].copy())
    dept_label = selected_dept

    # ── HEADER ──
    st.title("📈 CHRO Dashboard — Tendworks")
    st.caption(
        f"Workforce Attrition Risk Intelligence  •  {dept_label}  •  "
        f"{datetime.now().strftime('%Y-%m-%d  %H:%M')}"
    )
    st.divider()

    # ── KPIs ──
    total    = len(results)
    critical = int((results["Risk_Level"] == "CRITICAL").sum())
    high     = int((results["Risk_Level"] == "HIGH").sum())
    medium   = int((results["Risk_Level"] == "MEDIUM").sum())
    avg_risk = results["Attrition_Risk_Score"].mean()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("👥 Employees",      total)
    c2.metric("🔴 Critical",       critical,
              delta=f"{critical/total*100:.1f}%", delta_color="inverse" if critical > 0 else "off")
    c3.metric("🟠 High Risk",      high,
              delta=f"{high/total*100:.1f}%", delta_color="inverse")
    c4.metric("🟡 Medium Risk",    medium,
              delta=f"{medium/total*100:.1f}%", delta_color="inverse")
    c5.metric("⚠️ Avg Risk Score", f"{avg_risk:.1%}")
    st.divider()

    # ── OHLC CANDLESTICK (always all-dept) ──
    st.subheader("📈 Department Attrition Risk — Benchmark View")
    st.caption(
        "Each line tracks one risk metric across all departments (highest → lowest avg risk). "
        "⬜ White = Average  |  🔵 Blue = Median  |  🔴 Red = Max  |  🟢 Green = Min  |  "
        "Department names labeled at the end of the Avg line."
    )
    dept_summary = render_dept_candlestick(all_results)
    st.divider()

    # ── SPARKLINES ──
    st.subheader("📉 Per-Department Risk Sparklines")
    st.caption("Individual employee risk spread inside each department.")
    render_dept_sparklines(all_results)
    st.divider()

    # # ── AI EXECUTIVE SUMMARY (PRD F3) ──
    # st.subheader("🤖 AI Executive Summary")
    # summary_data = {
    #     "total"          : total,
    #     "critical"       : critical,
    #     "critical_pct"   : critical / total * 100,
    #     "high_risk"      : high,
    #     "high_risk_pct"  : high / total * 100,
    #     "medium_risk"    : medium,
    #     "medium_risk_pct": medium / total * 100,
    #     "avg_risk"       : avg_risk,
    #     "dept_summary"   : dept_summary,
    # }

    # ── AI EXECUTIVE SUMMARY (PRD F3) ──
    st.subheader("🤖 AI Executive Summary")
    summary_data = {
        "total"          : total,
        "critical"       : critical,
        "critical_pct"   : critical / total * 100,
        "high_risk"      : high,
        "high_risk_pct"  : high / total * 100,
        "medium_risk"    : medium,
        "medium_risk_pct": medium / total * 100,
        "avg_risk"       : avg_risk,
        "dept_summary"   : dept_summary,
    }

    if not GEMINI_API_KEY:
        st.warning("⚠️ Add GEMINI_API_KEY to your .env file to enable Gemini AI narratives.")
        if st.button("📋 Generate Local Summary (no API needed)", key="gen_local"):
            local_text = _local_narrative(summary_data)
            st.session_state["narrative"]      = local_text
            st.session_state["narrative_ts"]   = pd.Timestamp.now().strftime("%H:%M:%S")
            st.session_state["narrative_src"]  = "local"
    else:
        col_btn1, col_btn2 = st.columns([2, 3])
        with col_btn1:
            gen_clicked = st.button("✨ Generate AI Narrative", key="gen_ai", type="primary")
        with col_btn2:
            st.caption("")

        if gen_clicked:
            status = st.empty()
            status.info("🔄 Calling Gemini… (max ~25 s, auto-fallback if quota hit)")
            narrative, used_api = generate_risk_narrative(summary_data)
            status.empty()
            st.session_state["narrative"]     = narrative
            st.session_state["narrative_ts"]  = pd.Timestamp.now().strftime("%H:%M:%S")
            st.session_state["narrative_src"] = "gemini" if used_api else "local"

    if "narrative" in st.session_state:
        src   = st.session_state.get("narrative_src", "local")
        ts    = st.session_state.get("narrative_ts", "")
        badge = "✨ Gemini AI" if src == "gemini" else "📋 Local rule-based"
        st.caption(f"{badge} · Generated at {ts}")
        st.info(st.session_state["narrative"])
    st.divider()

    # ── DISTRIBUTION + PIE ──
    st.subheader("📊 Risk Analysis")
    col1, col2 = st.columns(2)
    with col1:
        render_risk_distribution(results)
    with col2:
        render_risk_pie(results)
    st.divider()

    # ── TABLES ──
    st.subheader("📋 Employee Data")
    tab1, tab2, tab3 = st.tabs(
        ["🔴 High / Critical Risk", "📊 By Department", "👥 All Employees"]
    )
    with tab1:
        render_high_risk_table(results)
    with tab2:
        render_department_table(all_results)
    with tab3:
        st.write(f"Showing {len(results)} employees")
        display_cols = [c for c in
                        ["Emp_ID", "Age", "Department", "Salary", "Overtime_Hours",
                         "Attrition_Risk_Score", "Risk_Level"]
                        if c in results.columns]
        disp = results[display_cols].copy()
        disp["Attrition_Risk_Score"] = disp["Attrition_Risk_Score"].map("{:.1%}".format)
        if "Salary" in disp.columns:
            disp["Salary"] = disp["Salary"].apply(
                lambda x: f"₹{x:,.0f}" if pd.notna(x) else "N/A"
            )
        st.dataframe(disp, use_container_width=True, hide_index=True)
    st.divider()

    # ── WHAT-IF SIMULATOR (PRD F2) ──
    render_what_if(employees, active_model, feature_names, threshold)

    # ── FOOTER ──
    st.divider()
    f1, f2, f3 = st.columns(3)
    f1.caption(f"Model: {model_label}  |  Recall: {rec_str}  |  Accuracy: {acc_str}")
    f2.caption(f"Employees: {total}  |  View: {dept_label}")
    f3.caption(f"Trained: {metadata.get('training_date', 'N/A')}")


if __name__ == "__main__":
    main()