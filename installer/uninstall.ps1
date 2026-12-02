# Removes KotoDub: stops the engine, deletes the app folder and its shortcuts.
# Ollama and its models are left installed (other apps may use them); the script says how to remove them.
param([string]$AppDir = (Join-Path $env:LOCALAPPDATA 'KotoDub'))
$AppName = 'KotoDub'
Write-Host "This removes $AppName from $AppDir." -ForegroundColor Yellow
if ((Read-Host 'Continue? (Y/N)') -notmatch '^[Yy]') { exit 0 }

$stop = Join-Path $AppDir 'dub-engine\stop-engine.bat'
if (Test-Path $stop) { & cmd /c "`"$stop`"" | Out-Null }

$desktop = [Environment]::GetFolderPath('Desktop')
$menu = Join-Path ([Environment]::GetFolderPath('Programs')) $AppName
$startup = Join-Path ([Environment]::GetFolderPath('Startup')) "$AppName.lnk"
Remove-Item (Join-Path $desktop "Start $AppName.lnk"), $startup -Force -ErrorAction SilentlyContinue
Remove-Item $menu -Recurse -Force -ErrorAction SilentlyContinue

Start-Sleep -Seconds 2
Remove-Item $AppDir -Recurse -Force -ErrorAction SilentlyContinue
if (Test-Path $AppDir) { Write-Host "Some files are still in use. Restart Windows and delete $AppDir by hand." -ForegroundColor Yellow }

Write-Host ''
Write-Host 'Done. Two things are left for you to remove if you want:' -ForegroundColor Green
Write-Host "  - The Chrome extension: open chrome://extensions and click Remove on $AppName."
Write-Host '  - Ollama and its translation model: Settings > Apps > Ollama > Uninstall.'
Write-Host '  - Downloaded voice models: the folders .cache\huggingface and panns_data in your user folder (several GB).'
Read-Host 'Press Enter to close'
