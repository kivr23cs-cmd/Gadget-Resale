@echo off
echo ============================================
echo   Gadget Resale Value Predictor - Startup
echo ============================================

echo.
echo [1/2] Starting Python ML Backend (port 5000)...
start "Python Backend" cmd /k "cd /d %~dp0backend && python app.py"

timeout /t 3 /nobreak >nul

echo [2/2] Starting Node.js Frontend (port 3000)...
start "Node.js Frontend" cmd /k "cd /d %~dp0frontend && node server.js"

timeout /t 2 /nobreak >nul

echo.
echo ============================================
echo   App running at: http://localhost:3000
echo   Python API at:  http://localhost:5000
echo ============================================
echo.
start http://localhost:3000/login
pause
