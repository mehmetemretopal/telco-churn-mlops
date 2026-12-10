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
FEATURES = NUMERIC + CATEGORICAL


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """TotalCharges içindeki boşluk karakterlerini NaN'a çevirir, sütunları seçer."""
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df[FEATURES]


def build_preprocessor() -> Pipeline:
    #ML modellerinin eğitimindeki birden fazla işlemi tek bir pipe ta toplar
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    #one hot encoder : categorik sutunları numeric hale cevirir
    categorical = OneHotEncoder(handle_unknown="ignore")
    column_transformer = ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", categorical, CATEGORICAL),
    ])
    return Pipeline([
        #Function Transformer verileri normal dağılıma dönüştürmek için kullanılır
        ("clean", FunctionTransformer(clean)),
        ("columns", column_transformer),
    ])