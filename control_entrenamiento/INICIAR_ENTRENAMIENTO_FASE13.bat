@echo off
setlocal
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
title CIRYN-1 - Iniciar / Reanudar Annealing Fase 13 (40M)

cd /d "%~dp0.."

set "PY_CMD=uv run python"
if exist ".venv\Scripts\python.exe" set "PY_CMD=.venv\Scripts\python.exe"

%PY_CMD% scripts\phase13_control.py preflight
if errorlevel 1 goto :end_pause

echo.
echo Selecciona la duracion de esta sesion (se elige [2] automaticamente en 10 s):
echo   [1] Bloque de 2 horas  (4 hilos CPU - rapido)
echo   [2] Bloque de 3 horas  (4 hilos CPU - RECOMENDADO, ~2 sesiones en total)
echo   [3] Bloque de 4 horas  (4 hilos CPU - sesion larga)
echo   [4] Bloque de 3 horas  (3 hilos CPU - modo silencioso si usas la PC)
echo   [5] Cancelar y salir
echo.

choice /c 12345 /n /t 10 /d 2 /m "Elige una opcion [1-5]: "
if errorlevel 5 goto :cancelled
if errorlevel 4 goto :opt_quiet
if errorlevel 3 goto :opt_4h
if errorlevel 2 goto :opt_3h
if errorlevel 1 goto :opt_2h

:opt_2h
%PY_CMD% scripts\phase13_control.py start --minutes 120 --threads 4
goto :end_pause

:opt_3h
%PY_CMD% scripts\phase13_control.py start --minutes 180 --threads 4
goto :end_pause

:opt_4h
%PY_CMD% scripts\phase13_control.py start --minutes 240 --threads 4
goto :end_pause

:opt_quiet
%PY_CMD% scripts\phase13_control.py start --minutes 180 --threads 3
goto :end_pause

:cancelled
echo.
echo Operacion cancelada por el usuario.

:end_pause
echo.
pause
endlocal
