# Build standalone Windows desktop app: dist\OocyteLab\OocyteLab.exe
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Invoke-Checked {
    param(
        [string]$Label,
        [scriptblock]$Command
    )
    & $Command
    if ($LASTEXITCODE -ne 0) {
        throw "$Label failed with exit code $LASTEXITCODE"
    }
}

Write-Host "1/3 Building React frontend..." -ForegroundColor Cyan
Push-Location frontend
try {
    if (-not (Test-Path "node_modules")) {
        Invoke-Checked "npm ci" { npm ci }
    }
    Invoke-Checked "npm run build" { npm run build }
} finally {
    Pop-Location
}

$exeDir = Join-Path $PSScriptRoot "dist\OocyteLab"
$exePath = Join-Path $exeDir "OocyteLab.exe"
$exeDataDir = Join-Path $exeDir "data"
$backupDataDir = Join-Path $PSScriptRoot ".dist_data_backup_tmp"

# Preserve existing desktop user data (projects, annotations, presets, ML model) across rebuilds
$hadExistingData = $false
if (Test-Path $exeDataDir) {
    if (Test-Path $backupDataDir) {
        Remove-Item -Path $backupDataDir -Recurse -Force
    }
    Write-Host "Backing up existing desktop user data before PyInstaller rebuild..." -ForegroundColor Yellow
    Move-Item -Path $exeDataDir -Destination $backupDataDir -Force
    $hadExistingData = $true
}

Write-Host "2/3 Packaging OocyteLab.exe with PyInstaller..." -ForegroundColor Cyan
try {
    Invoke-Checked "PyInstaller build" { uv run pyinstaller --noconfirm --clean OocyteLab.spec }
} finally {
    if ($hadExistingData -and (Test-Path $backupDataDir)) {
        if (-not (Test-Path $exeDir)) {
            New-Item -ItemType Directory -Path $exeDir -Force | Out-Null
        }
        if (Test-Path $exeDataDir) {
            Remove-Item -Path $exeDataDir -Recurse -Force
        }
        Move-Item -Path $backupDataDir -Destination $exeDataDir -Force
        Write-Host "Restored preserved desktop user data to $exeDataDir" -ForegroundColor Green
    }
}

Write-Host "3/3 Syncing project data & creating launcher shortcut..." -ForegroundColor Cyan
if ((-not $hadExistingData) -and (Test-Path (Join-Path $PSScriptRoot "data")) -and (-not (Test-Path $exeDataDir))) {
    Copy-Item -Path (Join-Path $PSScriptRoot "data") -Destination $exeDataDir -Recurse -Force
}

# Create convenient shortcut in project root
$ws = New-Object -ComObject WScript.Shell
$lnk = $ws.CreateShortcut((Join-Path $PSScriptRoot "OocyteLab.lnk"))
$lnk.TargetPath = $exePath
$lnk.WorkingDirectory = $exeDir
$lnk.Description = "OocyteLab — H&E Egg Segmentation & Morphometry"
$lnk.Save()

Write-Host "Done! Launch: $exePath (or double-click OocyteLab.lnk)" -ForegroundColor Green
