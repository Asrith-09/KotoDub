' Runs start-engine.bat with no window, so the engine keeps running (and restarts itself) even if windows are closed.
' To stop it, double-click stop-engine.bat.
Set sh = CreateObject("WScript.Shell")
dir = CreateObject("Scripting.FileSystemObject").GetParentFolderName(WScript.ScriptFullName)
sh.CurrentDirectory = dir
sh.Run "cmd /c """ & dir & "\start-engine.bat""", 0, False
