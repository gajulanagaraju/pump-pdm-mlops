<#
.SYNOPSIS
    Runs the full local Pump PdM MLOps demo pipeline (Synthetic Data -> Correlation ->
    Pump-Rotation Training & Calibration -> Drift Detection -> Pytest).
#>
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "`n[1/4] Generating multi-pump synthetic datasets..." -ForegroundColor Cyan
python -m src.data.synthetic_generator --failure-modes FM-01_cavitation FM-03_bearing_degradation FM-06_blockage --n-pumps 6 --days 20 --events-per-pump 3

Write-Host "`n[2/4] Establishing sensor correlation, lag lead-time & Granger causality..." -ForegroundColor Cyan
python -m src.analysis.correlation --dataset FM-01_cavitation
python -m src.analysis.correlation --dataset FM-03_bearing_degradation
python -m src.analysis.correlation --dataset FM-06_blockage

Write-Host "`n[3/4] Running pump-rotation training, tuning & probability calibration..." -ForegroundColor Cyan
python -m src.training.tune_and_train --dataset FM-01_cavitation --horizon 60 --holdout P-01 --n-trials 8

Write-Host "`n[4/4] Running Drift Monitor (with synthetic calibration shift injection)..." -ForegroundColor Cyan
python -m src.monitoring.drift_monitor --dataset FM-01_cavitation --pump P-01 --inject-drift --shift-pct 0.18

Write-Host "`nDone! Start the live dashboard with:" -ForegroundColor Green
Write-Host "  uvicorn src.serving.api:app --host 0.0.0.0 --port 8000" -ForegroundColor Yellow
Write-Host "Or start the full Docker Compose MLOps stack:" -ForegroundColor Green
Write-Host "  docker compose -f docker/docker-compose.yml up --build -d" -ForegroundColor Yellow
