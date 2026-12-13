@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo Installation failed with exit code %RC%.
    echo %* | findstr /I "\-Silent" >nul
    if errorlevel 1 pause
    exit /b %RC%
)
echo %* | findstr /I "\-Silent" >nul
if errorlevel 1 pause
exit /b 0
