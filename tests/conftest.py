import numpy as np
import pandas as pd
import pytest

from src.features.preprocess import CATEGORICAL

LEVELS = {
    "gender": ["Female", "Male"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)",
                      "Credit card (automatic)"],
}


def make_customers(n: int, seed: int = 0) -> pd.DataFrame:
    """Ham CSV ile ayni bicimde sentetik musteri verisi (DVC verisine ihtiyac duymadan)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.choice(LEVELS[c], n) for c in CATEGORICAL})
    df["customerID"] = [f"C{i:05d}" for i in range(n)]
    df["SeniorCitizen"] = rng.integers(0, 2, n)
    df["tenure"] = rng.integers(0, 73, n)
    df["MonthlyCharges"] = rng.uniform(18, 120, n).round(2)
    df["TotalCharges"] = (df["MonthlyCharges"] * df["tenure"]).round(2).astype(str)
    df.loc[df["tenure"] == 0, "TotalCharges"] = " "  # gercek veride oldugu gibi bosluk
    df["Churn"] = rng.choice(["Yes", "No"], n, p=[0.27, 0.73])
    return df


@pytest.fixture
def customers() -> pd.DataFrame:
    return make_customers(300)
