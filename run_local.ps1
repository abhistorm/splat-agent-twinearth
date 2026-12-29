# TwinEarth.ai - one-command local run on Windows (PowerShell / VS Code terminal)
$ErrorActionPreference = "Stop"
if (-not (Test-Path ".venv")) { python -m venv .venv }
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt httpx
& .\.venv\Scripts\python.exe -m unittest discover -s tests
Write-Host "`nStarting website at http://127.0.0.1:8000  (Ctrl+C to stop)`n"
& .\.venv\Scripts\python.exe -m uvicorn splat_agent.api:app --reload --port 8000
