@echo off
echo Removing Dragon Board...
powershell -NoProfile -Command "Remove-Item -Force -ErrorAction SilentlyContinue ([Environment]::GetFolderPath('Desktop') + '\Draw on Desktop.lnk')"
echo.
echo The shortcut is gone. Your drawings are kept in %APPDATA%\DragonBoard
echo (delete that folder if you want them gone too).
echo To change your wallpaper back: Settings ^> Personalization ^> Background.
pause
