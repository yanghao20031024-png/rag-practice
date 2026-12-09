@echo off
setlocal
set HF_HUB_OFFLINE=1
set PYTHONIOENCODING=utf-8
set PYTHONPATH=%~dp0
"%~dp0.venv\Scripts\python.exe" %*
