@echo off
setlocal
set "APP_DIR=%~dp0"
if "%APP_DIR:~-1%"=="\" set "APP_DIR=%APP_DIR:~0,-1%"

if exist "%APP_DIR%\packaging\windows\install.cmd" (
    if exist "%APP_DIR%\dist\fits-preview\fits-preview.exe" (
        call "%APP_DIR%\packaging\windows\install.cmd" %*
        exit /b %ERRORLEVEL%
    )
)

echo Installing py-fits-preview dev checkout registry entries...
reg add "HKCU\Software\Classes\.fit" /ve /d "py_fits_preview_file" /f >nul
reg add "HKCU\Software\Classes\.fits" /ve /d "py_fits_preview_file" /f >nul
reg add "HKCU\Software\Classes\.fts" /ve /d "py_fits_preview_file" /f >nul
reg add "HKCU\Software\Classes\py_fits_preview_file" /ve /d "FITS Image" /f >nul
reg add "HKCU\Software\Classes\py_fits_preview_file\shell\open\command" /ve /d "cmd.exe /c \"cd /d \"%APP_DIR%\" && uv run pythonw launcher.py \"%%1\"\"" /f >nul

echo Done! py-fits-preview (dev checkout) is registered for .fit/.fits/.fts files.
echo Tip: For a standalone install with Add/Remove Programs support, run:
echo   powershell -NoProfile -ExecutionPolicy Bypass -File packaging\build_windows.ps1
echo   packaging\windows\install.cmd
pause
