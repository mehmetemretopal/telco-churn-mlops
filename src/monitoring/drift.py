"""Veri kaymasi (data drift) izleme.

Referans veri (modelin egitildigi batch'ler) ile yeni gelen batch'i Evidently ile
karsilastirir; HTML rapor + JSON ozet uretir. Yeni batch'te etiket varsa
champion modelin o batch'teki performansini da hesaplar.

    python -m src.monitoring.drift                                  # batch_1+batch_2 -> batch_3
    python -m src.monitoring.drift --simulate-drift                 # yapay kayma ile demo
    python -m src.monitoring.drift --no-model --fail-on-drift       # kayma varsa cikis kodu 1
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from evidently import Report
from evidently.presets import DataDriftPreset

from src.features.preprocess import FEATURES, clean

with open("configs/params.yaml") as f:
    CFG = yaml.safe_load(f)
TARGET = CFG["split"]["target"]
BATCH_DIR = Path("data/batches")
OUT_DIR = Path("reports")


def load_batches(names: list[str]) -> pd.DataFrame:
    return pd.concat([pd.read_csv(BATCH_DIR / f"{n}.csv") for n in names], ignore_index=True)


def simulate_drift(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Demo icin yapay kayma: fiyat artisi, daha yeni musteriler, aylik sozlesmeye kayis."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["MonthlyCharges"] = df["MonthlyCharges"] * 1.3
    df["tenure"] = (df["tenure"] * 0.5).round().astype(int)
    flip = rng.random(len(df)) < 0.5
    df.loc[flip, "Contract"] = "Month-to-month"
    return df


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, drift_share: float = 0.5):
    """Evidently raporunu calistirir; (snapshot, ozet sozlugu) dondurur."""
    ref, cur = clean(reference), clean(current)
    snapshot = Report([DataDriftPreset(drift_share=drift_share)]).run(
        current_data=cur, reference_data=ref
    )
    columns, n_drifted, share = {}, 0, 0.0
    for m in snapshot.dict()["metrics"]:
        cfg = m["config"]
        if cfg["type"].endswith("DriftedColumnsCount"):
            n_drifted, share = int(m["value"]["count"]), float(m["value"]["share"])
        elif cfg["type"].endswith("ValueDrift"):
            score = float(m["value"])
            # Wasserstein/JS gibi mesafelerde buyuk deger, p-degerli testlerde kucuk deger kaymadir
            is_pvalue = "p_value" in cfg["method"].lower() or "test" in cfg["method"].lower()
            drifted = score < cfg["threshold"] if is_pvalue else score >= cfg["threshold"]
            columns[cfg["column"]] = {
                "method": cfg["method"], "score": round(score, 4),
                "threshold": cfg["threshold"], "drift": bool(drifted),
            }
    summary = {
        "n_columns": len(FEATURES),
        "n_drifted": n_drifted,
        "drift_share": round(share, 4),
        "dataset_drift": share >= drift_share,
        "columns": columns,
    }
    return snapshot, summary


def model_performance(current: pd.DataFrame) -> dict:
    """Champion modelin yeni batch'teki performansi (etiket varsa)."""
    import mlflow
    from mlflow import MlflowClient
    from mlflow.sklearn import load_model
    from sklearn.metrics import f1_score, recall_score, roc_auc_score

    name = os.getenv("MODEL_NAME", "telco-churn")
    alias = os.getenv("MODEL_ALIAS", "champion")
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    version = MlflowClient().get_model_version_by_alias(name, alias).version
    model = load_model(f"models:/{name}@{alias}")
    if model is None:
        raise RuntimeError(f"Model yuklenemedi: models:/{name}@{alias}")
    y = (current[TARGET] == "Yes").astype(int)
    proba = model.predict_proba(current.drop(columns=[TARGET]))[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "model_version": str(version),
        "f1": round(float(f1_score(y, pred)), 4),
        "recall": round(float(recall_score(y, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y, proba)), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", nargs="+", default=["batch_1", "batch_2"])
    ap.add_argument("--current", default="batch_3")
    ap.add_argument("--drift-share", type=float, default=0.5,
                    help="Kayan sutun orani bu degere ulasirsa veri seti kaymis sayilir")
    ap.add_argument("--simulate-drift", action="store_true")
    ap.add_argument("--no-model", action="store_true", help="Model performansini hesaplama")
    ap.add_argument("--fail-on-drift", action="store_true")
    args = ap.parse_args()

    reference = load_batches(args.reference)
    current = load_batches([args.current])
    tag = args.current
    if args.simulate_drift:
        current, tag = simulate_drift(current), f"{args.current}_simulated"

    snapshot, summary = drift_report(reference, current, args.drift_share)
    summary = {"reference": args.reference, "current": tag, **summary}
    if not args.no_model and TARGET in current:
        summary["model"] = model_performance(current)

    OUT_DIR.mkdir(exist_ok=True)
    snapshot.save_html(str(OUT_DIR / f"drift_{tag}.html"))
    (OUT_DIR / f"drift_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    drifted = [c for c, v in summary["columns"].items() if v["drift"]]
    print(f"Referans: {'+'.join(args.reference)}  ->  Yeni: {tag}")
    print(f"Kayan sutun: {summary['n_drifted']}/{summary['n_columns']} "
          f"(oran {summary['drift_share']:.2f}) {drifted}")
    print(f"Veri seti kaymasi: {'VAR' if summary['dataset_drift'] else 'yok'}")
    if "model" in summary:
        print(f"Champion model performansi: {summary['model']}")
    print(f"Rapor: {OUT_DIR / f'drift_{tag}.html'}")
    return 1 if args.fail_on_drift and summary["dataset_drift"] else 0


if __name__ == "__main__":
    sys.exit(main())
