@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0uninstall.ps1" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo Uninstall failed with exit code %RC%.
    echo %* | findstr /I "\-Silent" >nul
    if errorlevel 1 pause
    exit /b %RC%
)
exit /b 0
