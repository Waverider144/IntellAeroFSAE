@echo off
setlocal EnableDelayedExpansion

for %%I in ("%~dp0..") do set "ROOT=%%~fI"
cd /d "%ROOT%"

if exist "%ROOT%\.env.local.bat" (
  call "%ROOT%\.env.local.bat"
) else (
  if defined PYTHONPATH (
    set "PYTHONPATH=%ROOT%\src;%PYTHONPATH%"
  ) else (
    set "PYTHONPATH=%ROOT%\src"
  )
)

where py >nul 2>nul
if %ERRORLEVEL%==0 (
  py -3 -m fsae_aero.cli desktop %*
  exit /b %ERRORLEVEL%
)

python -m fsae_aero.cli desktop %*
exit /b %ERRORLEVEL%
