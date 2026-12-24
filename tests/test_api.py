import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import src.api.main as api
from src.api.schemas import CUSTOMER_EXAMPLE
from src.features.preprocess import build_preprocessor
from tests.conftest import make_customers

EXAMPLE = CUSTOMER_EXAMPLE


@pytest.fixture
def client(monkeypatch):
    """MLflow registry yerine sentetik veriyle egitilmis kucuk bir model yukler."""
    df = make_customers(300)
    model = Pipeline([("preprocess", build_preprocessor()),
                      ("model", LogisticRegression(max_iter=1000))])
    model.fit(df.drop(columns=["Churn"]), (df["Churn"] == "Yes").astype(int))

    def fake_load():
        api.state["model"] = model
        api.state["version"] = "test"
        api.state["importance"] = None

    monkeypatch.setattr(api, "load_model", fake_load)
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["model_version"] == "test"


def test_predict(client):
    r = client.post("/predict", json=EXAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["churn_prediction"] == (body["churn_probability"] >= api.THRESHOLD)
    assert body["model_version"] == "test"


def test_predict_totalcharges_bos_olabilir(client):
    r = client.post("/predict", json={**EXAMPLE, "TotalCharges": None})
    assert r.status_code == 200


@pytest.mark.parametrize("field,value", [("tenure", -1), ("SeniorCitizen", 2),
                                         ("MonthlyCharges", "pahali")])
def test_predict_gecersiz_girdi_422(client, field, value):
    assert client.post("/predict", json={**EXAMPLE, field: value}).status_code == 422


def test_predict_eksik_alan_422(client):
    body = {k: v for k, v in EXAMPLE.items() if k != "Contract"}
    assert client.post("/predict", json=body).status_code == 422


def test_model_yoksa_503(client):
    api.state.pop("model")
    assert client.post("/predict", json=EXAMPLE).status_code == 503


def test_reload(client):
    r = client.post("/reload")
    assert r.status_code == 200
    assert r.json() == {"status": "reloaded", "model_version": "test"}


def test_arayuz_sayfasi(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "/predict" in r.text


def test_importance_rapor_yoksa_404(client):
    assert client.get("/importance").status_code == 404


def test_importance(client):
    api.state["importance"] = {"importance": [{"feature": "tenure", "auc_drop": 0.1, "std": 0.01,
                                                "share": 1.0}], "ablation": []}
    r = client.get("/importance")
    assert r.status_code == 200
    assert r.json()["model_version"] == "test"
    assert r.json()["importance"][0]["feature"] == "tenure"
