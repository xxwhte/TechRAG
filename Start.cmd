@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Install dependencies first: uv sync --locked
  echo See docs\guide.html
  pause
  exit /b 1
)
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "PYTHONPATH="
if not exist "data\articles.sqlite" goto demo
if exist ".tools\dml\onnxruntime\__init__.py" if exist "data\bge-leads.npz" set "PYTHONPATH=%CD%\.tools\dml"
echo Starting local TechRAG. Stop with Ctrl+C.
".venv\Scripts\python.exe" -m techrag serve %*
goto done
:demo
".venv\Scripts\python.exe" -m techrag demo %*
:done
if not errorlevel 1 exit /b 0
echo Launch failed. See docs\guide.html
pause
exit /b 1
