@echo off
cd /d "%~dp0"
echo Starting DSKG Knowledge Graph Application...
python -m streamlit run app.py
pause