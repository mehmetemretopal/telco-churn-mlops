import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from mlflow import MlflowClient
from mlflow.artifacts import download_artifacts
from mlflow.exceptions import MlflowException
from mlflow.sklearn import load_model as load_sklearn_model

from src.api.schemas import Customer, Prediction
from src.models.importance import ARTIFACT as IMPORTANCE_ARTIFACT

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_NAME = os.getenv("MODEL_NAME", "telco-churn")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")
THRESHOLD = float(os.getenv("THRESHOLD", "0.5"))
STATIC_DIR = Path(__file__).parent / "static"

state: dict = {}


def load_model() -> None:
    """Registry'deki alias'in gosterdigi model surumunu yukler."""
    mlflow.set_tracking_uri(TRACKING_URI)
    mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    state["model"] = load_sklearn_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
    state["version"] = str(mv.version)
    state["importance"] = load_importance(mv.run_id)


def load_importance(run_id: str | None) -> dict | None:
    """Modelin run'indaki ozellik onemi raporu; eski surumlerde yoksa None."""
    if run_id is None:
        return None
    try:
        path = download_artifacts(run_id=run_id, artifact_path=IMPORTANCE_ARTIFACT)
    except (MlflowException, OSError):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield
    state.clear()


app = FastAPI(title="Telco Churn API", version="1.0.0", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def ui():
    """Tahmin formu (basit web arayuzu)."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_name": MODEL_NAME, "model_version": state.get("version")}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    model = state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model yuklu degil")
    X = pd.DataFrame([customer.model_dump()])
    proba = float(model.predict_proba(X)[0, 1])
    return Prediction(
        churn_probability=round(proba, 4),
        churn_prediction=proba >= THRESHOLD,
        model_version=state["version"],
    )

@app.get("/importance")
def importance():
    """Yuklu model surumunun ozellik onemi (permutation importance) ve ablasyon sonuclari."""
    report = state.get("importance")
    if report is None:
        raise HTTPException(
            status_code=404,
            detail="Bu model surumu icin ozellik onemi raporu yok "
                   "(python -m src.models.importance --version N)",
        )
    return {"model_version": state.get("version"), **report}


#/reload endpoint'i geri dönüş demosu için önemli: alias'ı değiştirince servis kapanmadan eski modele döner.
@app.post("/reload")
def reload_model():
    """Alias degistikten sonra servisi yeniden baslatmadan yeni modeli yukler."""
    load_model()
    return {"status": "reloaded", "model_version": state["version"]}