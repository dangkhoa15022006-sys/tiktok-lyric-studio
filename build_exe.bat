@echo off
chcp 65001 >nul
title Build TikTok Lyric Studio (.exe)
cd /d "%~dp0"
echo [*] Dang tao lai logo va dong goi TikTokLyricStudio.exe ...
python assets\make_logo.py
python -m PyInstaller --noconfirm --clean TikTokLyricStudio.spec
echo.
if exist "dist\TikTokLyricStudio\TikTokLyricStudio.exe" (
    echo [OK] Build thanh cong: dist\TikTokLyricStudio\TikTokLyricStudio.exe
) else (
    echo [LOI] Build that bai!
)
pause
