# Build standalone Windows desktop app: dist\OocyteLab\OocyteLab.exe
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "1/3 Building React frontend..." -ForegroundColor Cyan
Push-Location frontend
npm run build
Pop-Location

Write-Host "2/3 Packaging OocyteLab.exe with PyInstaller..." -ForegroundColor Cyan
uv run pyinstaller --noconfirm --clean OocyteLab.spec

Write-Host "3/3 Syncing project data & creating launcher shortcut..." -ForegroundColor Cyan
$exeDir = Join-Path $PSScriptRoot "dist\OocyteLab"
$exePath = Join-Path $exeDir "OocyteLab.exe"
$exeDataDir = Join-Path $exeDir "data"

if ((Test-Path (Join-Path $PSScriptRoot "data")) -and (-not (Test-Path $exeDataDir))) {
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
