#!/bin/bash
cd "/Users/saifahmed/Desktop/research paper projecr 1"
source .venv/bin/activate
lsof -ti :8000 | xargs kill 2>/dev/null
lsof -ti :8501 | xargs kill 2>/dev/null
trap "kill 0" EXIT
uvicorn app.main:app --port 8000 &
sleep 20
streamlit run frontend/streamlit_app.py