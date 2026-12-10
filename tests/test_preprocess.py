import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features.preprocess import FEATURES, build_preprocessor, clean


def test_clean_bos_totalcharges_nan_olur(customers):
    out = clean(customers)
    assert list(out.columns) == FEATURES
    assert out["TotalCharges"].dtype.kind == "f"
    assert out.loc[customers["TotalCharges"] == " ", "TotalCharges"].isna().all()


def test_clean_girdiyi_degistirmez(customers):
    before = customers.copy()
    clean(customers)
    assert customers.equals(before)


def test_preprocessor_nan_birakmaz(customers):
    X = build_preprocessor().fit_transform(customers)
    X = X.toarray() if hasattr(X, "toarray") else X
    assert X.shape[0] == len(customers)
    assert not np.isnan(X).any()


def test_bilinmeyen_kategori_hata_vermez(customers):
    pre = build_preprocessor().fit(customers)
    new = customers.head(3).copy()
    new["PaymentMethod"] = "Crypto"
    assert pre.transform(new).shape[0] == 3


def test_pipeline_olasilik_uretir(customers):
    y = (customers["Churn"] == "Yes").astype(int)
    model = Pipeline([("preprocess", build_preprocessor()),
                      ("model", LogisticRegression(max_iter=1000))])
    model.fit(customers.drop(columns=["Churn"]), y)
    proba = model.predict_proba(customers.drop(columns=["Churn"]).head(5))[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()
