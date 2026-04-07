@echo off
chcp 65001 >nul
echo ==================================================
echo       Roundtable Conference - System Starting
echo ==================================================

REM 檢查 Python
python --version >nul 2>&1
IF %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Cannot find Python. Please ensure Python is installed and added to PATH.
    pause
    exit /b
)

REM 建立並啟動虛擬環境 (如果不存在)
IF NOT EXIST "venv" (
    echo [System] Creating virtual environment...
    python -m venv venv
)

echo [System] Activating virtual environment...
call venv\Scripts\activate.bat

echo [System] Installing packages...
pip install -r requirements.txt -q

IF NOT EXIST ".env" (
    echo [Warning] .env file not found. Copying .env.example to .env
    copy .env.example .env
    echo Please make sure you enter your GEMINI_API_KEY in the .env file.
)

echo [System] Starting Web UI...
streamlit run web_app.py

pause
