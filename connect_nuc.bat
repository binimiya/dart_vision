@echo off
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"
set "PY=py"
where py >nul 2>nul || set "PY=python"
%PY% "%~dp0tools\nuc_ssh.py" %*
if errorlevel 1 pause
