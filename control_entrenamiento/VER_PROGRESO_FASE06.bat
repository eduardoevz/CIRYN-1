@echo off
setlocal
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
title CIRYN-1 - Ver Progreso Entrenamiento Fase 06 (212M)

cd /d "%~dp0.."

set "PY_CMD=uv run python"
if exist ".venv\Scripts\python.exe" set "PY_CMD=.venv\Scripts\python.exe"

%PY_CMD% scripts\phase06_control.py status

echo.
pause
endlocal
