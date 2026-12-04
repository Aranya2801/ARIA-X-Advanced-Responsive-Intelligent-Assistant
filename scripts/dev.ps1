# Starts the backend in a second window and the frontend in this one.
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")

Start-Process powershell -ArgumentList "-NoExit", "-Command",
    "Set-Location '$root\backend'; .\.venv\Scripts\uvicorn.exe main:app --reload --port 8000"

Set-Location "$root\frontend"
npm run dev
