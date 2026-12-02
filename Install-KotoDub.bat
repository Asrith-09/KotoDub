@echo off
REM Double-click this file to install KotoDub. It runs installer\install.ps1 (plain PowerShell you can read).
cd /d "%~dp0"
if not exist "installer\install.ps1" (
  echo Please right-click the downloaded zip, choose "Extract All", and run this file from the extracted folder.
  pause
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "installer\install.ps1" %*
