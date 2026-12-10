import os
from contextlib import asynccontextmanager
from pathlib import Path

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from mlflow import MlflowClient
from mlflow.sklearn import load_model as load_sklearn_model

from src.api.schemas import Customer, Prediction

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_NAME = os.getenv("MODEL_NAME", "telco-churn")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")
THRESHOLD = float(os.getenv("THRESHOLD", "0.5"))
STATIC_DIR = Path(__file__).parent / "static"

state: dict = {}


def load_model() -> None:
    """Registry'deki alias'in gosterdigi model surumunu yukler."""
    mlflow.set_tracking_uri(TRACKING_URI)
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS).version
    state["model"] = load_sklearn_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
    state["version"] = str(version)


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

#/reload endpoint'i geri dönüş demosu için önemli: alias'ı değiştirince servis kapanmadan eski modele döner.
@app.post("/reload")
def reload_model():
    """Alias degistikten sonra servisi yeniden baslatmadan yeni modeli yukler."""
    load_model()
    return {"status": "reloaded", "model_version": state["version"]}