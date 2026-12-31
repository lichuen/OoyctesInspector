# OocyteLab — Local browser launcher (Windows PowerShell)
param(
    [int]$Port = 8000,
    [switch]$Rebuild
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$distIndex = Join-Path $PSScriptRoot "frontend\dist\index.html"
$needsBuild = $Rebuild -or (-not (Test-Path $distIndex))

if (-not $needsBuild) {
    $distTime = (Get-Item $distIndex).LastWriteTimeUtc
    $newestSrc = Get-ChildItem -Path (Join-Path $PSScriptRoot "frontend\src") -Recurse -File |
        Sort-Object LastWriteTimeUtc -Descending |
        Select-Object -First 1
    if ($newestSrc -and $newestSrc.LastWriteTimeUtc -gt $distTime) {
        $needsBuild = $true
    }
}

if ($needsBuild) {
    Write-Host "Building frontend..." -ForegroundColor Cyan
    Push-Location frontend
    try {
        if (-not (Test-Path "node_modules")) {
            npm ci
            if ($LASTEXITCODE -ne 0) { throw "npm ci failed ($LASTEXITCODE)" }
        }
        npm run build
        if ($LASTEXITCODE -ne 0) { throw "npm run build failed ($LASTEXITCODE)" }
    } finally {
        Pop-Location
    }
}

$url = "http://127.0.0.1:$Port"
Write-Host "Starting OocyteLab at $url (browser opens automatically when ready)..." -ForegroundColor Green

$browserJob = Start-Job -ScriptBlock {
    param($targetUrl)
    $deadline = (Get-Date).AddSeconds(60)
    while ((Get-Date) -lt $deadline) {
        try {
            $resp = Invoke-WebRequest -Uri "$targetUrl/api/status" -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) {
                Start-Process $targetUrl
                return
            }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
} -ArgumentList $url

try {
    uv run uvicorn backend.main:app --host 127.0.0.1 --port $Port
} finally {
    if ($browserJob) {
        Stop-Job -Job $browserJob -ErrorAction SilentlyContinue | Out-Null
        Remove-Job -Job $browserJob -Force -ErrorAction SilentlyContinue | Out-Null
    }
}
