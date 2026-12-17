@echo off
setlocal
cd /d "%~dp0"
if not exist ".gpu\Scripts\python.exe" call setup.cmd
if errorlevel 1 goto failed
.gpu\Scripts\python.exe app.py
if not errorlevel 1 exit /b 0
:failed
echo Check README.md for setup instructions. Run only one server at a time.
pause
exit /b 1
