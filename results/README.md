# Results (28 December 2026)

| File | Contents |
|---|---|
| `test_results.txt` | Automated tests: 16 passed, 1 skipped (PyTorch not installed locally) |
| `SKAB_benchmark.json` | Anomaly detection on **real** pump-rig data |
| `live_replay_FM-01_cavitation_P-01.csv` | Every replayed minute around five **synthetic** P-01 failures: sensors, live and offline risk, alert state |
| `live_replay_FM-01_cavitation_P-01_summary.json` | Warning time per failure |

## Real data: SKAB

33 of 34 labelled recordings (`other-02` is excluded because its anomaly starts inside the baseline period). PR-AUC with all features; "no ML" is the largest deviation from the recording's own baseline.

| Model | Similar recordings | Unseen experiment group | False alarms, unseen group | Missed, unseen group |
|---|---|---|---|---|
| Random Forest | 0.946 | 0.873 | 21.0% | 23.9% |
| XGBoost | 0.938 | 0.875 | 9.5% | 35.3% |
| No ML | 0.800 | 0.757 | 46.1% | 11.8% |

False alarms are the share of normal windows flagged, including windows just after an anomaly ends. Anomalies cover 51.5% of the scored windows, so an uninformative model would score a PR-AUC of about 0.5.

SKAB is not run-to-failure data. These results say nothing about predicting a failure 60 minutes ahead.

## Synthetic data: live replay of P-01

| Model | Failures alerted | Warning time |
|---|---|---|
| Full sensors (Random Forest) | 4 of 5 | 30-70 min |
| Flow, pressure and current only (Logistic Regression) | 5 of 5 | 30-70 min |

Live and offline risk were equal to four decimals in all 180 windows compared. Alerts advance in 10-minute steps, so warning time depends on where those steps fall. The full-sensor miss (`P-01_EV01`) is borderline: offline evaluation caught it only 7 minutes ahead.

These failures come from the same generator as the training data, so they do not show how the models would perform on real pumps.

## Reproduce

```powershell
python -m pytest -v
python -m src.training.skab_benchmark
python -m src.data.synthetic_generator --failure-modes FM-01_cavitation --n-pumps 10 --days 60 --events-per-pump 5
python -m src.serving.live_check --out-dir results
```

The replay also needs both trained models from Cell 5 of the Colab notebook.
