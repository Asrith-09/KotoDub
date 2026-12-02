; Inno Setup script: builds KotoDub-Setup.exe (GitHub Actions runs this on every release tag).
; The wizard copies the app to %LOCALAPPDATA%\KotoDub without admin rights,
; then runs install.ps1 in a visible window to download Ollama, Python and the models.
#ifndef MyAppVersion
  #define MyAppVersion "0.0.0-dev"
#endif
#define MyAppName "KotoDub"

[Setup]
AppId={{6C1F3B2A-7E4D-4B8E-9A51-0E5C2D9F4A11}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher=KotoDub contributors
AppPublisherURL=https://github.com/Asrith-09/KotoDub
AppSupportURL=https://github.com/Asrith-09/KotoDub/issues
DefaultDirName={localappdata}\{#MyAppName}
DisableDirPage=yes
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=KotoDub-Setup
SetupIconFile=kotodub.ico
UninstallDisplayIcon={app}\installer\kotodub.ico
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Messages]
FinishedLabel=The app files are copied. A window is now downloading the voice and translation models (10 to 15 GB). Leave it open until it says "Almost done", then follow the 3 steps it shows.

[Files]
Source: "..\extension\*"; DestDir: "{app}\extension"; Flags: recursesubdirs ignoreversion
Source: "..\dub-engine\*"; DestDir: "{app}\dub-engine"; Flags: recursesubdirs ignoreversion; Excludes: ".venv\*,venv-qwen\*,__pycache__\*,prepared\*,casts\*,labels\*,test_out\*,*.log,api_key.txt,config.json"
Source: "*"; DestDir: "{app}\installer"; Flags: ignoreversion; Excludes: "*.iss"
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\CREDITS.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion

[Run]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\installer\install.ps1"" -AppDir ""{app}"""; Description: "Download the models and finish setup"; Flags: postinstall nowait

[UninstallRun]
Filename: "{cmd}"; Parameters: "/c ""{app}\dub-engine\stop-engine.bat"""; Flags: runhidden; RunOnceId: "StopEngine"

[UninstallDelete]
Type: filesandordirs; Name: "{app}\dub-engine\.venv"
Type: filesandordirs; Name: "{app}\dub-engine\venv-qwen"
Type: filesandordirs; Name: "{app}\dub-engine"
Type: files; Name: "{userdesktop}\Start {#MyAppName}.lnk"
Type: files; Name: "{userstartup}\{#MyAppName}.lnk"
Type: filesandordirs; Name: "{userprograms}\{#MyAppName}"
