@echo off
cd /d "%~dp0"
streamlit run app/app.py --server.port 8501 --server.address localhost
