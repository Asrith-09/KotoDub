# KotoDub installer for Windows 10/11.
# Installs everything a non-technical user needs, in order, and can be run again safely:
#   1. checks the PC (Windows, disk space, NVIDIA card, Chrome or Edge)
#   2. copies the app to %LOCALAPPDATA%\KotoDub (no admin rights needed)
#   3. installs Ollama if it is missing, allows the extension to talk to it, downloads the translation model
#   4. installs the voice engine (Python, PyTorch for NVIDIA, voice models)
#   5. makes Start / Stop shortcuts on the Desktop and in the Start menu
#   6. opens Chrome's extension page and copies the extension folder path, for the last 3 clicks
# Folder names (extension, dub-engine) must stay as they are: stop-engine.bat looks for 'dub-engine'.
# A log is written to %LOCALAPPDATA%\KotoDub\install.log.

param(
    [string]$AppDir = (Join-Path $env:LOCALAPPDATA 'KotoDub'),
    [string]$OllamaModel = 'qwen2.5:1.5b',
    [switch]$SkipOllama,
    [switch]$SkipEngine,
    [switch]$NoBrowser,
    [switch]$NoStart,     # don't start the engine at the end (for testing next to a running copy)
    [switch]$Unattended   # never wait for keyboard input (answers No to optional questions)
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # makes Invoke-WebRequest much faster
$AppName = 'KotoDub'
$GuideUrl = 'https://asrith-09.github.io/KotoDub/guide.html'
$TotalSteps = 6
$SourceRoot = Split-Path -Parent $PSScriptRoot   # the folder that holds extension\, engine\, installer\

New-Item -ItemType Directory -Force -Path $AppDir | Out-Null
try { Start-Transcript -Path (Join-Path $AppDir 'install.log') -Append | Out-Null } catch {}
$DetailsLog = Join-Path $AppDir 'install-details.log'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'   # Windows without Developer Mode can't make symlinks; harmless, just noisy
$env:PYTHONWARNINGS = 'ignore::UserWarning'
$Host.UI.RawUI.WindowTitle = "$AppName setup"

function Write-Step([int]$n, [string]$text) {
    Write-Host ''
    Write-Host "[$n/$TotalSteps] $text" -ForegroundColor Cyan
}
function Write-Ok([string]$text)   { Write-Host "  OK  $text" -ForegroundColor Green }
function Write-Note([string]$text) { Write-Host "  ..  $text" -ForegroundColor Gray }
function Write-Warn([string]$text) { Write-Host "  !!  $text" -ForegroundColor Yellow }

function Stop-Setup([string]$why, [string]$fix) {
    Write-Host ''
    Write-Host "Setup stopped: $why" -ForegroundColor Red
    if ($fix) { Write-Host "What to do: $fix" -ForegroundColor Yellow }
    Write-Host "You can run setup again at any time. Finished steps are skipped." -ForegroundColor Gray
    Write-Host "Log file: $(Join-Path $AppDir 'install.log')" -ForegroundColor Gray
    try { Stop-Transcript | Out-Null } catch {}
    if (-not $Unattended) { Read-Host 'Press Enter to close' }
    exit 1
}

function Invoke-Native([string]$exe, [string[]]$arguments, [string]$what) {
    # Native tools write progress to stderr. Windows PowerShell 5.1 would show that as red error text (and stop the
    # script), so stderr is merged in as plain text, shown on screen and saved to install-details.log for debugging.
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & $exe @arguments 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $DetailsLog -Append | Out-Host
    $code = $LASTEXITCODE; $ErrorActionPreference = $old
    if ($code -ne 0) { Stop-Setup "$what failed (code $code)." 'Check your internet connection and run setup again. Details are in install-details.log.' }
}

function Get-Download([string]$url, [string]$outFile) {
    for ($i = 1; $i -le 4; $i++) {
        try { Invoke-WebRequest -Uri $url -OutFile $outFile -UseBasicParsing; return }
        catch { Write-Warn "Download failed (try $i of 4): $($_.Exception.Message)"; Start-Sleep -Seconds (3 * $i) }
    }
    Stop-Setup "Could not download $url" 'Check your internet connection and run setup again.'
}

function Find-Browser {
    $candidates = @(
        "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
        "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
        "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe",
        "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe",
        "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe"
    )
    foreach ($c in $candidates) { if ($c -and (Test-Path $c)) { return $c } }
    return $null
}

function Find-Ollama {
    $cmd = Get-Command ollama -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $p = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
    if (Test-Path $p) { return $p }
    return $null
}

function Test-Ollama {
    try { Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/version' -TimeoutSec 3 | Out-Null; return $true } catch { return $false }
}

function New-Shortcut([string]$path, [string]$target, [string]$arguments, [string]$workDir, [string]$icon, [string]$description) {
    $shell = New-Object -ComObject WScript.Shell
    $s = $shell.CreateShortcut($path)
    $s.TargetPath = $target
    if ($arguments) { $s.Arguments = $arguments }
    if ($workDir) { $s.WorkingDirectory = $workDir }
    if ($icon -and (Test-Path $icon)) { $s.IconLocation = $icon }
    if ($description) { $s.Description = $description }
    $s.Save()
}

Write-Host "=============================================" -ForegroundColor Magenta
Write-Host "  $AppName setup: English dub for anime" -ForegroundColor Magenta
Write-Host "=============================================" -ForegroundColor Magenta
Write-Host "This downloads about 10 to 15 GB the first time. Keep this window open."
Write-Host "It is safe to close it and run setup again later: finished steps are skipped."

# ---------------------------------------------------------------- 1. checks
Write-Step 1 'Checking your PC'
if ([Environment]::OSVersion.Version.Major -lt 10) { Stop-Setup 'Windows 10 or 11 is needed.' '' }
if (-not [Environment]::Is64BitOperatingSystem) { Stop-Setup 'A 64-bit Windows is needed.' '' }
Write-Ok 'Windows version'

$drive = (Get-Item $AppDir).PSDrive
$freeGb = [math]::Round($drive.Free / 1GB, 1)
if ($freeGb -lt 20) { Stop-Setup "Only $freeGb GB free on drive $($drive.Name):, about 20 GB is needed." 'Free up some space (empty the Recycle Bin, uninstall unused games) and run setup again.' }
Write-Ok "$freeGb GB free on drive $($drive.Name):"

$VramMb = 0
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($smi) {
    try {
        $line = (& $smi.Source --query-gpu=name,memory.total --format=csv,noheader,nounits | Select-Object -First 1)
        $parts = $line.Split(',')
        $GpuName = $parts[0].Trim(); $VramMb = [int]$parts[1].Trim()
        Write-Ok "Graphics card: $GpuName ($([math]::Round($VramMb / 1024, 1)) GB)"
    } catch { Write-Warn 'Could not read the graphics card details.' }
}
if ($VramMb -eq 0) {
    Write-Warn 'No NVIDIA graphics card found. The app still works, but voices are made slowly on the processor.'
    $answer = if ($Unattended) { 'Y' } else { Read-Host '  Continue anyway? (Y/N)' }
    if ($answer -notmatch '^[Yy]') { Stop-Setup 'Stopped at your request.' '' }
}
$Best = $VramMb -ge 5800
# 4-5 GB cards default to "Fast"; the optional "Best, low memory" mode (4-bit, slower, lower quality) is set up so it can be chosen.
$LowMem = ($VramMb -ge 3500) -and ($VramMb -lt 5800)
if ($Best) { Write-Ok 'Your card can make best-quality voices.' }
elseif ($LowMem) { Write-Ok 'Your card uses the Fast voice. The optional low-memory best quality will also be set up.' }

$Browser = Find-Browser
if (-not $Browser) { Stop-Setup 'Google Chrome or Microsoft Edge was not found.' 'Install Chrome from https://www.google.com/chrome/ and run setup again.' }
Write-Ok "Browser: $Browser"

# ---------------------------------------------------------------- 2. copy files
Write-Step 2 "Copying $AppName to $AppDir"
$resolvedSource = (Resolve-Path $SourceRoot).Path.TrimEnd('\')
$resolvedApp = (Resolve-Path $AppDir).Path.TrimEnd('\')
if ($resolvedSource -ne $resolvedApp) {
    foreach ($part in @('extension', 'dub-engine', 'installer')) {
        $from = Join-Path $SourceRoot $part
        if (-not (Test-Path $from)) { Stop-Setup "The '$part' folder is missing next to the installer." 'Download the full zip again, right-click it, choose "Extract All", then run setup from the extracted folder.' }
        # /E copies subfolders; .venv, caches and user data in the app folder are left alone on updates
        robocopy $from (Join-Path $AppDir $part) /E /NFL /NDL /NJH /NJS /NP /XD .venv venv-qwen __pycache__ prepared casts labels test_out _shift | Out-Null
        if ($LASTEXITCODE -ge 8) { Stop-Setup "Copying the $part folder failed." 'Make sure the app is not running (use "Stop KotoDub") and try again.' }
    }
    foreach ($f in @('LICENSE', 'CREDITS.md', 'README.md')) {
        $p = Join-Path $SourceRoot $f
        if (Test-Path $p) { Copy-Item $p $AppDir -Force }
    }
    Write-Ok 'Files copied'
} else {
    Write-Ok 'Files are already in place'
}
$ExtDir = Join-Path $AppDir 'extension'
$EngineDir = Join-Path $AppDir 'dub-engine'

# ---------------------------------------------------------------- 3. Ollama + translation model
Write-Step 3 'Translation on your PC (Ollama)'
if ($SkipOllama) {
    Write-Note 'Skipped (-SkipOllama). You can use an API key in the extension instead.'
} else {
    $ollama = Find-Ollama
    if (-not $ollama) {
        Write-Note 'Installing Ollama (about 1 GB)...'
        $winget = Get-Command winget -ErrorAction SilentlyContinue
        if ($winget) {
            & $winget.Source install --id Ollama.Ollama -e --silent --accept-package-agreements --accept-source-agreements | Out-Host
        }
        $ollama = Find-Ollama
        if (-not $ollama) {
            $setupExe = Join-Path $env:TEMP 'OllamaSetup.exe'
            Get-Download 'https://ollama.com/download/OllamaSetup.exe' $setupExe
            Start-Process -FilePath $setupExe -ArgumentList '/VERYSILENT', '/NORESTART', '/SUPPRESSMSGBOXES' -Wait
            $ollama = Find-Ollama
        }
        if (-not $ollama) { Stop-Setup 'Ollama could not be installed.' 'Install it yourself from https://ollama.com/download and run setup again.' }
        Write-Ok 'Ollama installed'
    } else {
        Write-Ok 'Ollama is already installed'
    }

    # Let the Chrome extension call Ollama on this PC (only the in-browser listening mode needs it).
    $origins = [Environment]::GetEnvironmentVariable('OLLAMA_ORIGINS', 'User')
    $needRestart = $false
    if (-not $origins) {
        [Environment]::SetEnvironmentVariable('OLLAMA_ORIGINS', 'chrome-extension://*', 'User'); $needRestart = $true
    } elseif ($origins -notmatch 'chrome-extension://') {
        [Environment]::SetEnvironmentVariable('OLLAMA_ORIGINS', "$origins,chrome-extension://*", 'User'); $needRestart = $true
    }
    $env:OLLAMA_ORIGINS = [Environment]::GetEnvironmentVariable('OLLAMA_ORIGINS', 'User')
    Write-Ok 'The extension is allowed to use Ollama'

    if ($needRestart -or -not (Test-Ollama)) {
        Get-Process -Name 'ollama app', 'ollama' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 2
        $tray = Join-Path (Split-Path $ollama) 'ollama app.exe'
        if (Test-Path $tray) { Start-Process -FilePath $tray } else { Start-Process -FilePath $ollama -ArgumentList 'serve' -WindowStyle Hidden }
        for ($i = 0; $i -lt 30 -and -not (Test-Ollama); $i++) { Start-Sleep -Seconds 2 }
    }
    if (-not (Test-Ollama)) { Stop-Setup 'Ollama did not start.' 'Open Ollama from the Start menu, then run setup again.' }

    Write-Note "Downloading the translation model $OllamaModel (about 1 GB)..."
    Invoke-Native $ollama @('pull', $OllamaModel) 'Downloading the translation model'
    Write-Ok "Translation model $OllamaModel ready"
}

# ---------------------------------------------------------------- 4. voice engine
Write-Step 4 'Voice engine (Python, PyTorch, voice models)'
if ($SkipEngine) {
    Write-Note 'Skipped (-SkipEngine).'
} else {
    $uv = Get-Command uv -ErrorAction SilentlyContinue
    $uvPath = if ($uv) { $uv.Source } else { Join-Path $env:USERPROFILE '.local\bin\uv.exe' }
    if (-not (Test-Path $uvPath)) {
        Write-Note 'Installing uv (a small Python installer)...'
        $uvScript = Join-Path $env:TEMP 'uv-install.ps1'
        Get-Download 'https://astral.sh/uv/install.ps1' $uvScript
        & powershell -NoProfile -ExecutionPolicy Bypass -File $uvScript | Out-Host
        if (-not (Test-Path $uvPath)) { Stop-Setup 'uv could not be installed.' 'Check your internet connection and run setup again.' }
    }
    Write-Ok 'uv ready'

    Push-Location $EngineDir
    try {
        $py = Join-Path $EngineDir '.venv\Scripts\python.exe'
        if (-not (Test-Path $py)) {
            Write-Note 'Creating the Python environment...'
            Invoke-Native $uvPath @('venv', '--python', '3.11', '.venv') 'Creating the Python environment'
        }
        Write-Note 'Installing Python packages (a few GB, this is the longest step)...'
        Invoke-Native $uvPath @('pip', 'install', '--python', $py, '-r', 'requirements.txt') 'Installing Python packages'
        if ($VramMb -gt 0) {
            Write-Note 'Installing PyTorch for NVIDIA cards...'
            Invoke-Native $uvPath @('pip', 'install', '--python', $py, '--reinstall', 'torch==2.6.0', 'torchaudio==2.6.0', '--index-url', 'https://download.pytorch.org/whl/cu124') 'Installing PyTorch'
            & $py -c "import torch,sys; ok=torch.cuda.is_available(); print('  ..  Graphics card ready:', ok); sys.exit(0 if ok else 3)"
            if ($LASTEXITCODE -ne 0) { Write-Warn 'PyTorch cannot see the graphics card. Updating the NVIDIA driver usually fixes this.' }
        }

        if ($Best -or $LowMem) {
            $qwenDir = Join-Path $EngineDir 'venv-qwen'
            $qpy = Join-Path $qwenDir 'Scripts\python.exe'
            if (-not (Test-Path $qpy)) {
                Write-Note 'Setting up best-quality voices (Qwen3-TTS)...'
                Invoke-Native $uvPath @('venv', '--python', '3.12', $qwenDir) 'Creating the best-quality voice environment'
            }
            Invoke-Native $uvPath @('pip', 'install', '--python', $qpy, 'qwen-tts', 'soundfile', 'librosa', 'requests') 'Installing best-quality voices'
            Invoke-Native $uvPath @('pip', 'install', '--python', $qpy, '--reinstall', 'torch==2.6.0', 'torchaudio==2.6.0', '--index-url', 'https://download.pytorch.org/whl/cu124') 'Installing PyTorch for best-quality voices'
            if ($LowMem) {
                Write-Note 'Adding the optional low-memory mode for your card (bitsandbytes, MIT)...'
                Invoke-Native $uvPath @('pip', 'install', '--python', $qpy, '--no-deps', 'bitsandbytes==0.50.2') 'Installing the low-memory mode'
            }
        }

        if (-not (Test-Path 'config.json')) { Copy-Item 'config.example.json' 'config.json' }
        if (-not (Test-Path 'voices\pool\pool.json')) {
            Write-Note 'Building the voice pool...'
            Invoke-Native $py @('build_pool.py') 'Building the voice pool'
        }
        if (Test-Path 'install_models.py') {
            Write-Note 'Downloading the voice models (several GB)...'
            $modelArgs = @('install_models.py'); if ($Best -or $LowMem) { $modelArgs += '--best' }
            Invoke-Native $py $modelArgs 'Downloading the voice models'
        } else {
            Write-Warn 'install_models.py not found: the models will download the first time you press Start.'
        }
        Write-Ok 'Voice engine ready'
    } finally { Pop-Location }
}

# ---------------------------------------------------------------- 5. shortcuts
Write-Step 5 'Making shortcuts'
$icon = Join-Path $AppDir 'installer\kotodub.ico'
$startVbs = Join-Path $EngineDir 'start-engine-hidden.vbs'
$stopBat = Join-Path $EngineDir 'stop-engine.bat'
$wscript = Join-Path $env:WINDIR 'System32\wscript.exe'
$desktop = [Environment]::GetFolderPath('Desktop')
$menu = Join-Path ([Environment]::GetFolderPath('Programs')) $AppName
New-Item -ItemType Directory -Force -Path $menu | Out-Null

New-Shortcut (Join-Path $desktop "Start $AppName.lnk") $wscript "`"$startVbs`"" $EngineDir $icon 'Starts the English dub engine in the background'
New-Shortcut (Join-Path $menu "Start $AppName.lnk") $wscript "`"$startVbs`"" $EngineDir $icon 'Starts the English dub engine in the background'
New-Shortcut (Join-Path $menu "Stop $AppName.lnk") $stopBat '' $EngineDir $icon 'Stops the English dub engine'
New-Shortcut (Join-Path $menu "Open the extension folder.lnk") (Join-Path $env:WINDIR 'explorer.exe') "`"$ExtDir`"" '' '' 'The folder to pick in Chrome (Load unpacked)'
New-Shortcut (Join-Path $menu "Uninstall $AppName.lnk") 'powershell.exe' "-NoProfile -ExecutionPolicy Bypass -File `"$(Join-Path $AppDir 'installer\uninstall.ps1')`"" $AppDir $icon "Removes $AppName"
$shell = New-Object -ComObject WScript.Shell
$url = $shell.CreateShortcut((Join-Path $menu "$AppName guide.url"))
$url.TargetPath = $GuideUrl; $url.Save()

$auto = if ($Unattended) { 'N' } else { Read-Host "  Start $AppName automatically when Windows starts? It uses your graphics card memory while running. (Y/N)" }
$startup = Join-Path ([Environment]::GetFolderPath('Startup')) "$AppName.lnk"
if ($auto -match '^[Yy]') { New-Shortcut $startup $wscript "`"$startVbs`"" $EngineDir $icon 'Starts the English dub engine' ; Write-Ok 'Starts with Windows' }
elseif (Test-Path $startup) { Remove-Item $startup -Force }
Write-Ok "Shortcuts: 'Start $AppName' on the Desktop, and a $AppName folder in the Start menu"

# ---------------------------------------------------------------- 6. engine + Chrome
Write-Step 6 'Starting the engine and opening Chrome'
if (-not $SkipEngine -and -not $NoStart) { Start-Process -FilePath $wscript -ArgumentList "`"$startVbs`"" -WorkingDirectory $EngineDir; Write-Ok 'Engine started in the background' }

try { Set-Clipboard -Value $ExtDir; $copied = $true } catch { $copied = $false }

if (-not $NoBrowser) {
    Start-Process -FilePath $Browser -ArgumentList 'chrome://extensions', $GuideUrl
    Start-Process -FilePath (Join-Path $env:WINDIR 'explorer.exe') -ArgumentList "`"$ExtDir`""
}

Write-Host ''
Write-Host '=============================================' -ForegroundColor Green
Write-Host '  Almost done! 3 clicks left in Chrome:' -ForegroundColor Green
Write-Host '=============================================' -ForegroundColor Green
Write-Host '  1. On the Extensions page, turn on "Developer mode" (top right).'
Write-Host '  2. Click "Load unpacked".'
if ($copied) {
    Write-Host '  3. In the window that opens, click the address bar at the top, press Ctrl+V'
    Write-Host '     (the folder is already copied for you), press Enter, then "Select Folder".'
} else {
    Write-Host "  3. Pick this folder and click ""Select Folder"": $ExtDir"
}
Write-Host ''
Write-Host "Then open an episode on Crunchyroll, click the $AppName icon and press Start."
Write-Host "Picture guide: $GuideUrl"
try { Stop-Transcript | Out-Null } catch {}
if (-not $Unattended) { Read-Host 'Press Enter to close this window' }
