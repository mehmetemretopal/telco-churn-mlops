import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features.preprocess import (
    FEATURES,
    build_preprocessor,
    clean,
    fill_total_charges,
    model_features,
)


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
    # ColumnTransformer seyrek ya da yogun donebilir; csr_matrix ikisini de duz diziye cevirir
    X = sparse.csr_matrix(build_preprocessor().fit_transform(customers)).toarray()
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


def test_fill_total_charges_eksikleri_tenure_carpi_aylik_ile_doldurur(customers):
    out = fill_total_charges(clean(customers))
    bos = customers["TotalCharges"] == " "
    assert bos.any()
    assert (out.loc[bos, "TotalCharges"] == out.loc[bos, "tenure"] * out.loc[bos, "MonthlyCharges"]).all()
    assert out["TotalCharges"].notna().all()


def test_ozellik_disarida_birakilabilir(customers):
    y = (customers["Churn"] == "Yes").astype(int)
    used = [f for f in FEATURES if f != "MonthlyCharges"]
    model = Pipeline([("preprocess", build_preprocessor(used)),
                      ("model", LogisticRegression(max_iter=1000))]).fit(customers, y)
    assert model_features(model) == used
    # clean() hala tum ham sutunlari dondurur: eski kayitli modeller bozulmaz
    assert "MonthlyCharges" in clean(customers).columns
