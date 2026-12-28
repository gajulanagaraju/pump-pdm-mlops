<#
.SYNOPSIS
    Syncs GPU-trained artifacts exported from Google Colab (`colab_mlops_bundle.zip`)
    into the local Docker Compose MLOps stack and hot-reloads the FastAPI Champion model.
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$BundleZip,
    [string]$ApiUrl = "http://localhost:8000"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$ArtifactsDir = Join-Path $RepoRoot "artifacts"

if (-not (Test-Path $BundleZip)) {
    throw "Bundle zip not found: $BundleZip"
}

Write-Host "Extracting Colab GPU MLOps bundle to $ArtifactsDir ..." -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $ArtifactsDir | Out-Null
Expand-Archive -Path $BundleZip -DestinationPath $ArtifactsDir -Force

Write-Host "Notifying local FastAPI server ($ApiUrl/v1/models/reload) ..." -ForegroundColor Cyan
try {
    $resp = Invoke-RestMethod -Method Post -Uri "$ApiUrl/v1/models/reload" -TimeoutSec 5
    Write-Host "Reloaded Champion model: $($resp.run_id)" -ForegroundColor Green
} catch {
    Write-Warning "API not running at $ApiUrl yet. Start it via Docker Compose or uvicorn."
}
