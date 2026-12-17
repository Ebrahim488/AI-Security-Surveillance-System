@echo off
setlocal
cd /d "%~dp0"
if not exist ".gpu\Scripts\python.exe" (
    python -c "import sys,struct; sys.exit(0 if sys.version_info[:2]==(3,14) and struct.calcsize('P')==8 else 1)" || (
        echo Install 64-bit Python 3.14 for Windows and add it to PATH.
        exit /b 1
    )
    python -m venv .gpu || exit /b 1
)
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
.gpu\Scripts\python.exe -m pip --version >nul 2>&1 || .gpu\Scripts\python.exe -m ensurepip || exit /b 1
set "SOURCE="
if exist "wheels\*.whl" set "SOURCE=--no-index --find-links=wheels"
.gpu\Scripts\python.exe -m pip install %SOURCE% -r requirements.txt || exit /b 1
.gpu\Scripts\python.exe -m pip check || exit /b 1
.gpu\Scripts\python.exe adapter.py
exit /b %errorlevel%
