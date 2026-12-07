$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv-monitoring\Scripts\python.exe"
$Script = Join-Path $ProjectRoot "monitoring\evidently_monitoring.py"
$ReportsDir = Join-Path $ProjectRoot "monitoring\reports"
$Log = Join-Path $ReportsDir "evidently_scheduled.log"

# Load the saved user-level dataset path for scheduled execution
$env:ROAD_SIGN_DATASET_DIR = [Environment]::GetEnvironmentVariable(
    "ROAD_SIGN_DATASET_DIR",
    "User"
)

if ([string]::IsNullOrWhiteSpace($env:ROAD_SIGN_DATASET_DIR)) {
    throw "ROAD_SIGN_DATASET_DIR is not configured."
}

if (!(Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Monitoring Python environment not found: $Python"
}

if (!(Test-Path -LiteralPath $Script -PathType Leaf)) {
    throw "Evidently monitoring script not found: $Script"
}

New-Item -ItemType Directory -Force -Path $ReportsDir | Out-Null
Set-Location -LiteralPath $ProjectRoot

& $Python $Script *>> $Log
exit $LASTEXITCODE