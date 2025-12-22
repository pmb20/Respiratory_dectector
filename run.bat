@echo off
cd /d "C:\Users\user\Desktop\respiratory_disease_detector"
pip install Flask numpy plotly --quiet
echo 🌐 Starting Respiratory Disease Detector...
echo 📱 Open: http://localhost:5000
echo ⏱️  Press Ctrl+C to stop
echo.
python simulation/app.py
pause