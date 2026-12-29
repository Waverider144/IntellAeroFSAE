@echo off
setlocal EnableDelayedExpansion

for %%I in ("%~dp0..") do set "WIN_ROOT=%%~fI"
set "PORT=%INTELLAERO_PORT%"
if "%PORT%"=="" set "PORT=8765"

for /f "delims=" %%W in ('wsl wslpath -a "%WIN_ROOT%"') do set "WSL_ROOT=%%W"
if "%WSL_ROOT%"=="" (
  echo [ERROR] Failed to resolve WSL2 path for "%WIN_ROOT%". Make sure WSL2 is installed.
  exit /b 1
)

echo Launching IntellAero-FSAE Studio backend inside WSL2 (%WSL_ROOT%) on port %PORT%...
start "IntellAero-FSAE WSL Backend" cmd /c wsl bash -lc "cd '%WSL_ROOT%' && PYTHONPATH='%WSL_ROOT%/src:${PYTHONPATH:-}' python3 -m fsae_aero.cli gui --host 127.0.0.1 --port %PORT% --no-browser %*"

timeout /t 2 /nobreak >nul
set "URL=http://127.0.0.1:%PORT%/"

set "EDGE_EXE=%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
if not exist "%EDGE_EXE%" set "EDGE_EXE=%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"
if exist "%EDGE_EXE%" (
  "%EDGE_EXE%" --app="%URL%" --window-size=1440,900
  exit /b 0
)

set "CHROME_EXE=%ProgramFiles%\Google\Chrome\Application\chrome.exe"
if exist "%CHROME_EXE%" (
  "%CHROME_EXE%" --app="%URL%" --window-size=1440,900
  exit /b 0
)

start "" "%URL%"
