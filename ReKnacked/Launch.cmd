@echo off
setlocal
cd /d "%~dp0"

set "PY=py -3"
%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if not errorlevel 1 goto check
set "PY=python"
%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if not errorlevel 1 goto check
echo Python 3.10 or later is required. Install Python and run Launch.cmd again.
pause
exit /b 1

:check
call :check_requirements
if not errorlevel 1 goto launch

echo.
echo Knacked requires PySide6-Essentials, NumPy and Pillow.
echo One or more required modules are missing or cannot be imported.
echo Installing requirements may require an internet connection.
choice /C YN /N /M "Install requirements now? [Y/N] "
if errorlevel 2 exit /b 0
if not errorlevel 1 exit /b 1

%PY% -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 goto install_failed
call :check_requirements
if errorlevel 1 goto install_failed

:launch
%PY% "%~dp0knacked_character.py" --ui
if errorlevel 1 (
    pause
    exit /b 1
)
exit /b 0

:install_failed
echo.
echo Installation failed or a required module still cannot be imported.
echo Check the messages above and run Launch.cmd again.
pause
exit /b 1

:check_requirements
%PY% -c "from PySide6 import QtCore, QtGui, QtWidgets; import numpy; from PIL import Image" >nul 2>nul
exit /b %errorlevel%
