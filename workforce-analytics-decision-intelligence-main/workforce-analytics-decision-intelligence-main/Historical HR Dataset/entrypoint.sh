#!/bin/bash
# ====================================================
# entrypoint.sh — Docker entry point
# Tendworks Private Limited  |  PRD §5.5
# ====================================================
# Usage:
#   docker run -e MODE=api       ...   → FastAPI on :8000
#   docker run -e MODE=dashboard ...   → Streamlit on :8501
#   docker run -e MODE=train     ...   → train models and exit
# ====================================================

set -e

MODE="${MODE:-api}"

echo "▶ Starting in mode: $MODE"

case "$MODE" in

  api)
    echo "🚀 Launching FastAPI on port 8000 …"
    exec uvicorn api:app \
         --host 0.0.0.0 \
         --port 8000 \
         --workers 2
    ;;

  dashboard)
    echo "📊 Launching Streamlit dashboard on port 8501 …"
    exec streamlit run dashboard.py \
         --server.port 8501 \
         --server.address 0.0.0.0 \
         --server.headless true \
         --browser.gatherUsageStats false
    ;;

  train)
    echo "🏋️  Running data generation …"
    python gene_hr-data.py
    echo "🏋️  Training models …"
    python model.py
    echo "✅ Training complete. Models saved to ./models/"
    ;;

  *)
    echo "❌ Unknown MODE: $MODE"
    echo "   Valid values: api | dashboard | train"
    exit 1
    ;;

esac