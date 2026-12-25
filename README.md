# Telco Churn MLOps

End-to-end MLOps pipeline for customer churn prediction.

## Technologies
DVC · MLflow · FastAPI · Docker · GitHub Actions · Evidently

## Installation
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
dvc pull                                            # data/raw + data/batches
```

> pandas is pinned to 2.3.3 because Evidently 0.7.x does not work with pandas 3.

## Usage
```bash
# 1. Split data (test_holdout + batch_1/2/3, stratified)
python -m src.data.split_batches

# 2. Train and register in MLflow (sqlite:///mlflow.db)
python -m src.models.train --batches batch_1 --register
python -m src.models.train --batches batch_1 batch_2 --register
mlflow ui --backend-store-uri sqlite:///mlflow.db

# 3. Point the champion alias at a version (rollback = point it back)
python -m src.models.set_alias --list         # versions and aliases
python -m src.models.set_alias --version 2    # move champion, then reload the API (--no-reload to skip)
# Uses Docker's MLflow (localhost:5000) when it is running, otherwise sqlite:///mlflow.db;
# override with --tracking-uri or MLFLOW_TRACKING_URI. The two registries have separate version numbers.

# 4. API
uvicorn src.api.main:app --reload            # http://localhost:8000/docs
curl -X POST localhost:8000/reload           # reload after an alias change

# 5. Docker (MLflow server + API)
docker compose up --build
# Register a model in the container's MLflow:
MLFLOW_TRACKING_URI=http://localhost:5000 python -m src.models.train --batches batch_1 batch_2 --register
python -m src.models.set_alias --version 1
#   PowerShell: $env:MLFLOW_TRACKING_URI="http://localhost:5000"; python -m src.models.train ... --register

# 6. Drift monitoring (reference: batch_1+batch_2, new: batch_3)
python -m src.monitoring.drift                    # reports/drift_batch_3.html + .json
python -m src.monitoring.drift --simulate-drift   # demo with synthetic drift
python -m src.monitoring.drift --fail-on-drift    # exit code 1 when dataset drift is detected

# 7. Feature importance (runs automatically during training; backfill for existing versions:)
python -m src.models.importance --version 1      # logs feature_importance.json to the model's run
curl localhost:8000/importance                   # served for the loaded model version

# Tests
pytest -q && ruff check src tests
```

## CI/CD
`.github/workflows/ci.yml` runs on every push to main and every PR: ruff + pytest (synthetic data, no DVC
or MLflow needed) → Docker image build and import check. On Linux it installs `requirements-ci.txt`.

## Status
- [x] Project skeleton
- [x] Data splitting and DVC
- [x] Training pipeline + MLflow
- [x] API + Docker
- [x] CI/CD
- [x] Monitoring (drift)
- [x] Feature importance (permutation importance + top-k ablation) and simplified UI
- [x] MonthlyCharges excluded from the model (`configs/params.yaml: features.exclude`): it is 99.9% determined by
      the services and got a negative coefficient. The UI still asks for it and computes TotalCharges = tenure × MonthlyCharges.
      `clean()` still returns every raw column, so older registered versions keep loading (rollback works).
