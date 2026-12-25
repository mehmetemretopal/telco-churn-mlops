from collections.abc import Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
# Ham girdi sutunlari. Bir modelin hangilerini kullandigi build_preprocessor(features=...) ile secilir;
# clean() hepsini dondurmeye devam eder, cunku kayitli eski modeller bu fonksiyonu adiyla cagirir.
FEATURES = NUMERIC + CATEGORICAL


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """TotalCharges içindeki boşluk karakterlerini NaN'a çevirir, sütunları seçer."""
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df[FEATURES]


def fill_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    """Eksik TotalCharges'i tenure * MonthlyCharges ile doldurur.

    Veride bos olanlar tenure=0 olan yeni musterilerdir; dogru deger 0'dir (medyan degil).
    Arayuz de toplam ucreti ayni formulle hesapladigi icin egitim ve tahmin tutarli kalir.
    """
    df = df.copy()
    df["TotalCharges"] = df["TotalCharges"].fillna(df["tenure"] * df["MonthlyCharges"])
    return df


def model_features(model: Pipeline) -> list[str]:
    """Egitilmis Pipeline(preprocess, model)'in gercekten kullandigi ham sutunlar (FEATURES sirasiyla)."""
    columns: ColumnTransformer = model.named_steps["preprocess"].named_steps["columns"]
    # Egitilmis ColumnTransformer kullanilmayan sutunlari ("remainder", "drop", [...]) olarak da listeler
    used = {c for _, trans, cols in columns.transformers_ if trans != "drop" for c in cols}
    return [f for f in FEATURES if f in used]


def build_preprocessor(features: Sequence[str] | None = None) -> Pipeline:
    """features: modelin kullanacagi ham sutunlar; None ise hepsi."""
    used = FEATURES if features is None else [f for f in FEATURES if f in features]
    #ML modellerinin eğitimindeki birden fazla işlemi tek bir pipe ta toplar
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    #one hot encoder : categorik sutunları numeric hale cevirir
    categorical = OneHotEncoder(handle_unknown="ignore")
    column_transformer = ColumnTransformer([
        ("num", numeric, [c for c in used if c in NUMERIC]),
        ("cat", categorical, [c for c in used if c in CATEGORICAL]),
    ])
    return Pipeline([
        #FunctionTransformer kendi yazdığımız fonksiyonları (clean, fill_total_charges) pipeline adımına çevirir
        ("clean", FunctionTransformer(clean)),
        ("fill_total", FunctionTransformer(fill_total_charges)),
        ("columns", column_transformer),
    ])
