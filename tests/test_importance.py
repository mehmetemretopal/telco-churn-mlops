from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features.preprocess import FEATURES, build_preprocessor
from src.models.importance import build_report
from tests.conftest import make_customers


def _xy(df):
    return df.drop(columns=["Churn"]), (df["Churn"] == "Yes").astype(int)


def test_build_report():
    X_tr, y_tr = _xy(make_customers(300, seed=1))
    X_te, y_te = _xy(make_customers(150, seed=2))
    model = Pipeline([("preprocess", build_preprocessor()),
                      ("model", LogisticRegression(max_iter=1000))]).fit(X_tr, y_tr)
    rep = build_report(model, X_tr, y_tr, X_te, y_te)

    imp = rep["importance"]
    assert sorted(r["feature"] for r in imp) == sorted(FEATURES)
    drops = [r["auc_drop"] for r in imp]
    assert drops == sorted(drops, reverse=True)
    assert abs(sum(r["share"] for r in imp) - 1) < 0.01
    assert all(r["share"] >= 0 for r in imp)

    abl = rep["ablation"]
    assert [a["k"] for a in abl] == sorted(a["k"] for a in abl)
    assert abl[-1]["k"] == len(FEATURES)
    assert abl[0]["features"] == [r["feature"] for r in imp][: abl[0]["k"]]


def test_rapor_yalnizca_modelin_kullandigi_ozellikleri_icerir():
    X_tr, y_tr = _xy(make_customers(300, seed=1))
    X_te, y_te = _xy(make_customers(150, seed=2))
    used = [f for f in FEATURES if f != "MonthlyCharges"]
    model = Pipeline([("preprocess", build_preprocessor(used)),
                      ("model", LogisticRegression(max_iter=1000))]).fit(X_tr, y_tr)
    rep = build_report(model, X_tr, y_tr, X_te, y_te)

    assert "MonthlyCharges" not in [r["feature"] for r in rep["importance"]]
    assert rep["excluded_features"] == ["MonthlyCharges"]
    assert rep["ablation"][-1]["k"] == len(used)
    # Ablasyonun son satiri modelin kendisiyle ayni hat: ayni AUC
    assert rep["ablation"][-1]["roc_auc"] == rep["baseline_roc_auc"]
