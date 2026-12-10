# prophet-lims

MSc Research Project, National College of Ireland.
Predictive autoscaling for a LIMS API on Azure Kubernetes Service: HPA vs scheduled KEDA vs Prophet-based KEDA.

Setup and run steps are in the configuration manual. MIMIC-IV raw data is not included.

## Run

```
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python gen_workload.py
python smape_check.py
```

## Files

- `mimic_*.py` - MIMIC-IV data preparation and checks
- `gen_workload.py`, `evaluate.py`, `run_seeds.py`, `smape_check.py` - batch regressor experiments
- `forecast30.py`, `long_horizon.py`, `mimic_yearly.py` - holiday experiments
- `make_replay.py`, `train_forecaster.py`, `make_scheduled_keda.py` - replay plans, forecast, scheduled scaler
- `forecaster/` - service that returns pod count to KEDA
- `lims-api/` - Spring Boot API
- `replayer/` - Fortio load replay
- `k8s/` - Kubernetes manifests and scalers
- `start_replay.sh`, `run_experiment.sh` - run the experiment
- `analyse_runs.py`, `calibrate.py`, `stats_test.py` - analysis
- `results/` - results and plots