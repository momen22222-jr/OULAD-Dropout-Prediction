@echo off
cd /d "%~dp0"
echo Starting the dashboard. The first start can take a minute...
if not exist venv\Scripts\activate.bat (echo Creating environment... & python -m venv venv)
call venv\Scripts\activate.bat
echo Checking packages...
python -c "import streamlit, sklearn, plotly, pandas, pyarrow, joblib" 2>nul || (echo Installing packages, this takes a few minutes... & pip install -r dashboard\requirements.txt)
if not exist models\best_model.joblib (echo Training the model, about 20 seconds... & python dashboard\train_dashboard_model.py)
echo Opening the dashboard in your browser. Keep this window open.
echo.| streamlit run dashboard/app.py
echo.
echo The dashboard stopped. Read any red text above.
pause
