#!/bin/sh
# Service dispatcher for the shared image.
set -e
case "$1" in
  bootstrap)
    # Idempotent: build data + train only when no champion model exists yet.
    if [ ! -f /app/models/registry.json ]; then
      decision-engine data && decision-engine train
    else
      echo "champion model present - skipping bootstrap"
    fi ;;
  api)       exec uvicorn decision_engine.api.app:app --host 0.0.0.0 --port 8000 --workers "${API_WORKERS:-2}" ;;
  worker)    exec decision-engine worker ;;
  producer)  exec decision-engine produce ;;
  dashboard) exec streamlit run src/decision_engine/dashboard/app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true ;;
  research)  exec python research/experiments/run_all.py ;;
  *)         exec "$@" ;;
esac
