from src.monitoring.drift import drift_report, simulate_drift
from tests.conftest import make_customers


def test_ayni_dagilimda_kayma_yok():
    ref, cur = make_customers(1000, seed=1), make_customers(500, seed=2)
    _, summary = drift_report(ref, cur)
    assert summary["dataset_drift"] is False
    assert summary["n_drifted"] <= 1


def test_yapay_kayma_yakalanir():
    ref, cur = make_customers(1000, seed=1), make_customers(500, seed=2)
    _, summary = drift_report(ref, simulate_drift(cur))
    drifted = {c for c, v in summary["columns"].items() if v["drift"]}
    assert {"MonthlyCharges", "tenure", "Contract"} <= drifted


def test_dusuk_esikle_veri_seti_kaymasi():
    ref, cur = make_customers(1000, seed=1), make_customers(500, seed=2)
    _, summary = drift_report(ref, simulate_drift(cur), drift_share=0.1)
    assert summary["dataset_drift"] is True
