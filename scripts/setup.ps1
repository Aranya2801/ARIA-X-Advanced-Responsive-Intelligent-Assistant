# One-time setup on Windows (PowerShell). Run from the repo root:
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
    Write-Host "created .env (add your API keys there, or leave them empty for offline mode)"
}

python -m venv backend\.venv
& backend\.venv\Scripts\python.exe -m pip install -q --upgrade pip
& backend\.venv\Scripts\pip.exe install -q -r backend\requirements-dev.txt

if ($env:WITH_WORDVEC -eq "1") {
    & backend\.venv\Scripts\pip.exe install -q spacy
    & backend\.venv\Scripts\python.exe -m spacy download en_core_web_md
}

Push-Location frontend
npm install --no-fund --no-audit
Pop-Location
Write-Host "done. run scripts\dev.ps1"
