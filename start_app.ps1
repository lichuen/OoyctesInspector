# OocyteLab — One-click launcher (Windows PowerShell)
# Starts the FastAPI backend (which serves the built React app) and opens the browser.

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path "frontend\dist\index.html")) {
    Write-Host "Building frontend..." -ForegroundColor Cyan
    Push-Location frontend
    npm install
    npm run build
    Pop-Location
}

Write-Host "Starting OocyteLab at http://127.0.0.1:8000 ..." -ForegroundColor Green
Start-Job -ScriptBlock {
    Start-Sleep -Seconds 2
    Start-Process "http://127.0.0.1:8000"
} | Out-Null

uv run uvicorn backend.main:app --host 127.0.0.1 --port 8000
