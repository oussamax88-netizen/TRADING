# Dragon Board launcher. Run with Windows PowerShell (powershell.exe).
#   no arguments  -> opens the drawing board (drawing mode ON)
#   -ApplyOnly    -> just puts the current board on the desktop
#   -MakeIcon     -> writes the jewel icon used by the desktop shortcut
param([switch]$ApplyOnly, [string]$MakeIcon)

Add-Type -AssemblyName System.Windows.Forms, System.Drawing
try {
    $src = Get-Content -Raw -Path (Join-Path $PSScriptRoot 'DragonBoard.cs')
    Add-Type -TypeDefinition $src -ReferencedAssemblies System.Windows.Forms, System.Drawing -Language CSharp

    [DragonBoard]::Init((Join-Path $env:APPDATA 'DragonBoard'))
    if ($MakeIcon)      { [DragonBoard]::SaveIcon($MakeIcon) }
    elseif ($ApplyOnly) { [DragonBoard]::ApplyOnly() }
    else                { [DragonBoard]::RunBoard() }
}
catch {
    [System.Windows.Forms.MessageBox]::Show("Dragon Board hit a problem:`n`n$($_.Exception.Message)", 'Dragon Board') | Out-Null
    exit 1
}
