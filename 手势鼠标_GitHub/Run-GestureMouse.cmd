@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "GESTURE_PYTHON=%USERPROFILE%\.conda\envs\cyy\python.exe"
if not exist "%GESTURE_PYTHON%" set "GESTURE_PYTHON=python"
if "%~1"=="--check" (
    "%GESTURE_PYTHON%" demo.py --headless --frames 30
) else (
    "%GESTURE_PYTHON%" demo.py --record recordings/demo.mp4
)
set "GESTURE_EXIT=%ERRORLEVEL%"
popd
if not "%GESTURE_EXIT%"=="0" if not "%~1"=="--check" pause
exit /b %GESTURE_EXIT%
