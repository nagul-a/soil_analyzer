@echo off
echo ============================================
echo  Soil Classifier - Setup and Launch
echo ============================================

echo.
echo [1/3] Installing dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: pip install failed. Make sure Python is installed.
    pause & exit /b 1
)

echo.
echo [2/3] Training models...
py train_model.py
if errorlevel 1 (
    echo ERROR: Model training failed.
    pause & exit /b 1
)

echo.
echo [3/3] Starting Flask app...
echo Open your browser at: http://127.0.0.1:5000
echo Press Ctrl+C to stop the server.
echo.
py app.py
pause
