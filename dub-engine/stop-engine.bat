@echo off
REM Stops the Anime Dub Engine: the restart loop and everything it started.
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'cmd.exe' -and $_.CommandLine -like '*dub-engine*start-engine.bat*' } | ForEach-Object { taskkill /T /F /PID $_.ProcessId | Out-Null }"
echo Engine stopped.
ping -n 3 127.0.0.1 >nul
