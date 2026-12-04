# Installs Dragon Board: copies the app, sets the jewel wallpaper, and adds a
# "Draw on Desktop" shortcut (also opens with Ctrl+Alt+D).
$ErrorActionPreference = 'Stop'

$appDir = Join-Path $env:APPDATA 'DragonBoard\app'
New-Item -ItemType Directory -Force -Path $appDir | Out-Null
Copy-Item -Force (Join-Path $PSScriptRoot 'DragonBoard.ps1') $appDir
Copy-Item -Force (Join-Path $PSScriptRoot 'DragonBoard.cs')  $appDir

$script = Join-Path $appDir 'DragonBoard.ps1'
$icon   = Join-Path $appDir 'jewel.ico'
$ps     = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
$common = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$script`""

Write-Host 'Making the jewel icon...'
& $ps -NoProfile -ExecutionPolicy Bypass -File $script -MakeIcon $icon

Write-Host 'Setting the dragon jewel wallpaper...'
& $ps -NoProfile -ExecutionPolicy Bypass -File $script -ApplyOnly

Write-Host 'Creating the desktop shortcut...'
$desktop = [Environment]::GetFolderPath('Desktop')
$shell = New-Object -ComObject WScript.Shell
$lnk = $shell.CreateShortcut((Join-Path $desktop 'Draw on Desktop.lnk'))
$lnk.TargetPath = $ps
$lnk.Arguments = $common
$lnk.WorkingDirectory = $appDir
$lnk.IconLocation = "$icon,0"
$lnk.Hotkey = 'CTRL+ALT+D'
$lnk.Description = 'Turn on drawing mode on your desktop'
$lnk.Save()

Write-Host ''
Write-Host 'Done! Double-click "Draw on Desktop" (or press Ctrl+Alt+D) to start drawing.'
Write-Host 'Click "Done" or press Esc to stop. Your drawing stays on the desktop.'
