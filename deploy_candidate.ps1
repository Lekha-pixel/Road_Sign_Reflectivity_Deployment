param([switch]$ValidateOnly)

$ErrorActionPreference = "Stop"
$ProjectRoot = $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Model = Join-Path $ProjectRoot "models\best.pt"
$App = Join-Path $ProjectRoot "app.py"

function Stop-Deployment {
    param([string]$Message)
    Write-Host "
DEPLOYMENT CANCELLED: $Message" -ForegroundColor Red
    throw $Message
}

Write-Host "
=== ROADSiGHT AI - SAFE LOCAL CD ==="

# 1. Required files
Write-Host "
[1/4] Checking files..."

foreach ($Path in @($Python, $Model, $App)) {
    if (!(Test-Path -LiteralPath $Path -PathType Leaf)) {
        Stop-Deployment "Required file missing: $Path"
    }
}
Write-Host "Required files: OK"

# 2. Package imports
Write-Host "
[2/4] Checking Python packages..."

& $Python -c "import streamlit, ultralytics, torch, PIL, prometheus_client, pytest"

if ($LASTEXITCODE -ne 0) {
    Stop-Deployment "Python package import check failed."
}
Write-Host "Python packages: OK"

# 3. Ports
if (-not $ValidateOnly) {
    Write-Host "
[3/4] Checking ports..."

    foreach ($Port in @(8501, 8000)) {
        $Listeners = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)

        if ($Listeners.Count -gt 0) {
            $ListenerProcessIds = ($Listeners.OwningProcess | Sort-Object -Unique) -join ", "
            Stop-Deployment "Port $Port is occupied by PID(s): $ListenerProcessIds. No process was stopped."
        }

        Write-Host "Port $Port is available."
    }
}
else {
    Write-Host "
[3/4] Port checks skipped (validation-only mode)."
}

# 4. Syntax and tests
Write-Host "
[4/4] Checking Python syntax..."

$PythonFiles = @(
    "app.py",
    "mlops\model_selection.py",
    "mlops\selection_logic.py",
    "mlops\registry\roadsight_yolo_wrapper.py"
)

foreach ($File in $PythonFiles) {
    $FullPath = Join-Path $ProjectRoot $File

    if (!(Test-Path -LiteralPath $FullPath -PathType Leaf)) {
        Stop-Deployment "Source file missing: $File"
    }

    & $Python -m py_compile $FullPath

    if ($LASTEXITCODE -ne 0) {
        Stop-Deployment "Syntax check failed: $File"
    }

    Write-Host "Passed: $File"
}

Set-Location $ProjectRoot
& $Python -m pytest -v .\tests

if ($LASTEXITCODE -ne 0) {
    Stop-Deployment "Automated tests failed."
}

Write-Host "
All validation checks passed."

if ($ValidateOnly) {
    Write-Host "Validation-only mode: application was not launched."
    exit 0
}

Write-Host "
Starting RoadSight AI..."
Write-Host "Application: http://localhost:8501"
Write-Host "Metrics: http://localhost:8000"

& $Python -m streamlit run $App
