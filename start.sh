#!/bin/sh
# API on 8000 (internal), Streamlit UI on 7860 (the only port Hugging Face exposes)
uvicorn app.main:app --host 0.0.0.0 --port 8000 &
exec streamlit run ui/streamlit_app.py --server.port 7860 --server.address 0.0.0.0 \
    --server.headless true --server.enableXsrfProtection false --server.enableCORS false
