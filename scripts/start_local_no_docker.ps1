<#
.SYNOPSIS
    Starts the local Pump PdM MLOps stack natively on Windows WITHOUT Docker:
      1. Creates an isolated .venv (avoids global FastAPI/Starlette conflicts)
      2. Installs requirements.txt
      3. Launches MLflow Tracking UI (http://localhost:5000) in a new window
      4. Launches FastAPI Inference + Live Dashboard (http://localhost:8000)
#>
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Write-Host "Creating isolated Python virtual environment (.venv)..." -ForegroundColor Cyan
    python -m venv .venv
    & $VenvPy -m pip install --upgrade pip
    & $VenvPy -m pip install -r requirements.txt
}

$MlrunsUri = "file:///" + ((Join-Path $RepoRoot "artifacts\mlruns") -replace "\\", "/")
$env:MLFLOW_TRACKING_URI = $MlrunsUri

# Ensure a compatible Champion model exists for this exact .venv scikit-learn version
$ChampionPath = Join-Path $RepoRoot "artifacts\models\active_champion.joblib"
$NeedsTrain = -not (Test-Path $ChampionPath)
if (-not $NeedsTrain) {
    & $VenvPy -c "import joblib; joblib.load(r'$ChampionPath')" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Existing model was trained under a different scikit-learn version. Retraining in .venv..." -ForegroundColor Yellow
        $NeedsTrain = $true
    }
}
if ($NeedsTrain) {
    Write-Host "Running quick synthetic train + drift check in .venv..." -ForegroundColor Yellow
    if (-not (Test-Path (Join-Path $RepoRoot "data\parquet\FM-01_cavitation.parquet"))) {
        & $VenvPy -m src.data.synthetic_generator --failure-modes FM-01_cavitation --n-pumps 6 --days 20 --events-per-pump 3
    }
    & $VenvPy -m src.training.tune_and_train --dataset FM-01_cavitation --horizon 60 --holdout P-01 --n-trials 5
    & $VenvPy -m src.monitoring.drift_monitor --dataset FM-01_cavitation --pump P-01 --inject-drift
}

Write-Host "`nStarting MLflow Tracking UI on http://localhost:5000 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$RepoRoot'; & '$VenvPy' -m mlflow ui --backend-store-uri '$MlrunsUri' --host 127.0.0.1 --port 5000"

Write-Host "Starting FastAPI Inference & Live Operations Dashboard on http://localhost:8000 ..." -ForegroundColor Green
Write-Host "Tip: In a second terminal, replay holdout P-01 live with:" -ForegroundColor Yellow
Write-Host "  .\.venv\Scripts\python.exe -m src.serving.stream_simulator --dataset FM-01_cavitation --pump P-01 --speed 120`n" -ForegroundColor Yellow

& $VenvPy -m uvicorn src.serving.api:app --host 127.0.0.1 --port 8000
