@echo off
REM Starts the Anime Dub Engine. Keep this window open (minimised is fine) while you watch.
REM If the engine ever stops, it restarts automatically and the reason is written to engine.log / engine-errors.log.
REM To run it without a window (so it cannot be closed by accident), double-click start-engine-hidden.vbs instead.
cd /d "%~dp0"
title Anime Dub Engine - leave open while watching
:loop
.venv\Scripts\python.exe server.py 2>> engine-errors.log
echo %time% engine exited with code %errorlevel%, restarting (details in engine-errors.log)>> engine.log
echo Engine stopped (code %errorlevel%), restarting in 3 seconds...
ping -n 4 127.0.0.1 >nul
goto loop
