@echo off
REM DRAFT one-step setup for a new PC (public release). Not run on the development PC.
REM Installs Python packages with uv, checks the graphics card, then downloads the models with sizes and progress.
cd /d "%~dp0"
title Anime Live Dub - setup

where uv >nul 2>nul || (
  echo Installing uv (Python package manager)...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex" || goto :err
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)

echo Creating the Python environment...
uv venv --python 3.11 .venv || goto :err
uv pip install --python .venv\Scripts\python.exe -r requirements.txt || goto :err

echo Checking for an NVIDIA graphics card...
set BEST=
set LOWMEM=
for /f "tokens=*" %%m in ('nvidia-smi --query-gpu^=memory.total --format^=csv^,noheader^,nounits 2^>nul') do set VRAM=%%m
if defined VRAM (
  echo Found a graphics card with %VRAM% MB of video memory.
  uv pip install --python .venv\Scripts\python.exe --reinstall torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124 || goto :err
  if %VRAM% GEQ 5800 set BEST=--best
  rem 4-5 GB cards: "Fast" by default; the optional low-memory best quality (4-bit) is set up so it can be chosen
  if %VRAM% GEQ 3500 if %VRAM% LSS 5800 set BEST=--best
  if %VRAM% GEQ 3500 if %VRAM% LSS 5800 set LOWMEM=1
) else (
  echo No NVIDIA graphics card found: the voice will run on the processor and be slow.
)

if defined BEST (
  echo Your card can make best-quality voices. Setting up the Qwen3-TTS environment...
  uv venv --python 3.12 venv-qwen || goto :err
  uv pip install --python venv-qwen\Scripts\python.exe qwen-tts soundfile librosa requests || goto :err
  uv pip install --python venv-qwen\Scripts\python.exe --reinstall torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124 || goto :err
  if defined LOWMEM (
    echo Adding the optional low-memory mode for your card (bitsandbytes, MIT^)...
    uv pip install --python venv-qwen\Scripts\python.exe --no-deps bitsandbytes==0.50.2 || goto :err
  )
)

if not exist config.json copy config.example.json config.json >nul
if not exist voices\pool\pool.json (
  echo Getting the English voice pool (VCTK, CC BY 4.0, about 60 MB)...
  .venv\Scripts\python.exe build_pool.py || goto :err
)
echo Allowing the extension to use Ollama on this PC (if you use Ollama)...
setx OLLAMA_ORIGINS "chrome-extension://*" >nul
.venv\Scripts\python.exe install_models.py %BEST% || goto :err

echo.
echo Setup finished. Double-click start-engine to start, then load the extension in Chrome.
pause
exit /b 0

:err
echo.
echo Setup stopped because of an error (see above). Fix it and run setup again; finished steps are skipped.
pause
exit /b 1
