$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech

$AudioDir = "R:\vashista\pump-pdm-mlops\video\audio"
New-Item -ItemType Directory -Force -Path $AudioDir | Out-Null

$scenes = @(
    @{ id="scene1"; text="Welcome to the Centrifugal Pump Predictive Maintenance M L Ops Platform. Traditional prototype models often fail in industrial plants due to data leakage, unstable alarm thresholds, sensor drift, and black box alerts. This rebuilt production architecture catches one hundred percent of cavitation failures with sixty four minutes of average warning time and near zero false alarms." },
    @{ id="scene2"; text="Here is the end to end production architecture in six modular blocks. First, one minute pump telemetry enters from synthetic generators or plant SCADA historians. Second, strict data quality contracts and a unified feature engine eliminate training serving skew. Third, a correlation and causality engine validates sensor lead times. Fourth, heavy tuning and deep learning burst to Google Colab GPUs. Fifth, Fast A P I serves calibrated risk scores with SHAP sensor attribution. Finally, MLflow, drift monitors, Prometheus, and Grafana close the M L Ops loop." },
    @{ id="scene3"; text="Because public datasets lack realistic long horizon degradation, our physics informed synthetic generator simulates ten pumps across sixty days for all eight industrial failure modes, including cavitation, dry running, bearing degradation, and blockage. It injects real world pump stops, dropouts, frozen sensors, and prevented faults. Our unified feature engine computes one hundred thirty two rolling sixty minute, six hour, and twenty four hour baseline physics features identically offline and online." },
    @{ id="scene4"; text="Before training any model, the correlation engine proves which sensors actually predict failures. On cavitation, vibration and suction pressure show strong one hundred twenty minute precursor lead times with a massive zero point eight nine regime shift, and flow only sites remain feasible. On blockage, flow only coverage reaches fifty seven percent, making immediate deployment highly effective. In contrast, bearing degradation relies heavily on axial vibration and bearing temperature, with only three point six percent flow only coverage, clearly guiding where sensor retrofits deliver the highest return." },
    @{ id="scene5"; text="To keep costs near zero while training advanced models, we split compute across Google GPUs and local hardware. Heavy Optuna hyperparameter sweeps, CUDA accelerated XGBoost, PyTorch Transformer Fusion Lite, and unsupervised LSTM Autoencoders run on Google Colab NVIDIA T4 or L4 GPUs. Lightweight serving, MLflow tracking, Redpanda streaming, and Grafana monitoring run locally. On unseen holdout pump P zero one, both the full nine sensor model and the three sensor flow only model caught all five failures with zero false alarms." },
    @{ id="scene6"; text="Here is the live M L Ops operations console running locally. A four state alert machine moves cleanly from normal to watch, warning, and alert using consecutive window persistence to eliminate single spike noise. Every alert includes sensor attribution mapped directly to maintenance inspection playbooks. Meanwhile, our statistical drift monitor tracks Population Stability Index and KS tests per sensor. Injecting an eighteen percent calibration shift instantly flags critical drift across sensors, alerting Prometheus and Grafana to trigger retraining." },
    @{ id="scene7"; text="Connecting this platform to real plant SCADA and CMMS data requires zero core model rewrites. First, map historian tags to the site flow only schema. Second, reconstruct failure events from critical red SCADA alarms, unplanned stops, and CMMS call outs, marking technician interventions as prevented. Third, run the correlation and quality audit. Fourth, deploy supervised models if fifteen or more failures exist, or start with our normal only Isolation Forest and LSTM Autoencoder paired with operator acknowledgements. Finally, validate in shadow mode for two to four weeks before automating work orders." },
    @{ id="scene8"; text="The entire system, including automated tests, Docker Compose observability, the GitHub repository, and the one click Google Colab GPU notebook, is ready for stakeholder demonstrations and real site onboarding. Explore the accompanying Notebook L M training guide for deep dives, commands, and presentation talking points." }
)

$meta = @()
foreach ($s in $scenes) {
    $wavPath = Join-Path $AudioDir "$($s.id).wav"
    $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $synth.SelectVoice("Microsoft Zira Desktop")
    $synth.Rate = 1
    $synth.Volume = 100
    $synth.SetOutputToWaveFile($wavPath)
    $synth.Speak($s.text)
    $synth.Dispose()

    # Read WAV duration from header (bytes 28..31 = byte rate, file length - 44 = data bytes)
    $bytes = [System.IO.File]::ReadAllBytes($wavPath)
    $byteRate = [BitConverter]::ToInt32($bytes, 28)
    $durSec = [Math]::Round(($bytes.Length - 44) / [double]$byteRate, 2)
    $meta += [PSCustomObject]@{ id = $s.id; wav = $wavPath; duration = $durSec }
    Write-Host "$($s.id): ${durSec}s -> $wavPath"
}

$meta | ConvertTo-Json -Depth 3 | Set-Content -Path (Join-Path $AudioDir "durations.json") -Encoding UTF8
