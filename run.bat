@echo off
title NEPSE AlphaVector v2

echo.
echo  =========================================================
echo   NEPSE AlphaVector v2  --  Nepal Stock Exchange Analytics
echo  =========================================================
echo.

REM Check Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo  [ERROR] Python not found. Install Python 3.9+ from https://python.org
    pause
    exit /b 1
)
echo  [OK] Python found:
python --version

REM Install / upgrade dependencies
echo.
echo  [1/3] Installing dependencies (this may take a minute first time)...
pip install streamlit plotly pandas numpy scikit-learn requests beautifulsoup4 packaging
if %errorlevel% neq 0 (
    echo  [ERROR] Failed to install dependencies.
    pause
    exit /b 1
)

REM Try optional packages (not required)
pip install xgboost lightgbm 2>nul
echo  [OK] Dependencies ready.

REM Create cache directory
if not exist "cache" mkdir cache

echo.
echo  [2/3] Checking app files...
if not exist "app.py" (
    echo  [ERROR] app.py not found! Make sure you are running this from the alphavector folder.
    pause
    exit /b 1
)
if not exist "data_utils.py" (
    echo  [ERROR] data_utils.py not found!
    pause
    exit /b 1
)
if not exist "nepse_stocks.py" (
    echo  [ERROR] nepse_stocks.py not found!
    pause
    exit /b 1
)
echo  [OK] All files present.

echo.
echo  [3/3] Starting AlphaVector...
echo.
echo  *** Open your browser at: http://localhost:8501 ***
echo  *** Press Ctrl+C in this window to stop.        ***
echo.

python -m streamlit run app.py ^
    --server.port 8501 ^
    --server.address localhost ^
    --server.headless false ^
    --browser.gatherUsageStats false

echo.
echo  App stopped.
pause
