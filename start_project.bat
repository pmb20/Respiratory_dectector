@echo off
echo 🚀 Starting Respiratory Disease Detector...
echo.

cd /d "C:\Users\user\Desktop\respiratory_disease_detector"

REM Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python not found! Install Python 3.8+ from python.org
    pause
    exit
)

REM Install minimal requirements
echo 📦 Installing required packages...
pip install Flask numpy plotly --quiet

REM Start the server
echo 🌐 Starting web server...
echo 📱 Open: http://localhost:5000
echo ⏱️  Press Ctrl+C to stop
echo.

python simulation/app.py