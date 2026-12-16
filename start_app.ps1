# OocyteLab — Local browser launcher (Windows PowerShell)
param(
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path "frontend\dist\index.html")) {
    Write-Host "Building frontend..." -ForegroundColor Cyan
    Push-Location frontend
    npm install
    npm run build
    Pop-Location
}

$url = "http://127.0.0.1:$Port"
Write-Host "Starting OocyteLab at $url ..." -ForegroundColor Green
Start-Job -ScriptBlock {
    param($targetUrl)
    Start-Sleep -Seconds 2
    Start-Process $targetUrl
} -ArgumentList $url | Out-Null

uv run uvicorn backend.main:app --host 127.0.0.1 --port $Port
