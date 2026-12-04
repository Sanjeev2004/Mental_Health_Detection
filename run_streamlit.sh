#!/bin/sh
cd "$(dirname "$0")"
exec streamlit run app/app.py --server.port 8501 --server.address localhost
