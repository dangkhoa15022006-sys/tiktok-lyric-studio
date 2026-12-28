@echo off
chcp 65001 >nul
title Build TikTok Lyric Studio Setup (.exe)
cd /d "%~dp0"

echo [*] 1/4 Tao lai logo va anh wizard Inno Setup...
python assets\make_logo.py
if errorlevel 1 goto :fail

echo [*] 2/4 Chuan bi runtime dong goi (FFmpeg, FFprobe, Node.js, WebView2)...
python scripts\prepare_runtime.py
if errorlevel 1 goto :fail

echo [*] 3/4 Dong goi ung dung bang PyInstaller...
python -m PyInstaller --noconfirm --clean TikTokLyricStudio.spec
if errorlevel 1 goto :fail

if not exist "dist\TikTokLyricStudio\TikTokLyricStudio.exe" goto :fail

echo [*] 4/4 Bien dich bo cai Inno Setup...
set "ISCC="
if exist "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if "%ISCC%"=="" if exist "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" set "ISCC=C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
if "%ISCC%"=="" if exist "C:\Program Files\Inno Setup 6\ISCC.exe" set "ISCC=C:\Program Files\Inno Setup 6\ISCC.exe"

if "%ISCC%"=="" (
    echo [WARN] Khong tim thay Inno Setup 6 (ISCC.exe). Da build xong dist\TikTokLyricStudio\TikTokLyricStudio.exe
    goto :done
)

"%ISCC%" installer\TikTokLyricStudio.iss
if errorlevel 1 goto :fail

echo.
echo [OK] Build bo cai thanh cong: dist\TikTokLyricStudio-Setup-*.exe
goto :done

:fail
echo.
echo [LOI] Build that bai!

:done
pause
