"""Ozellik onemi: permutation importance + top-k ablasyon.

Permutation importance: test setinde bir ozelligin degerleri karistirilir, ROC-AUC'deki dusus
o ozelligin modele katkisidir (Breiman 2001; Fisher, Rudin & Dominici 2019). Modelden bagimsizdir,
one-hot sutunlari degil ham ozelligi olctugu icin arayuzdeki alanlarla birebir eslesir.

Ablasyon: ozellikler onem sirasina gore dizilip yalnizca ilk k tanesiyle model yeniden egitilir.
"Az etkili alanlari cikarirsak ne kaybederiz?" sorusunu dogrudan cevaplar.

Sonuc modelin MLflow run'ina feature_importance.json olarak kaydedilir; API bunu /importance
ile sunar. Kullanim (mevcut bir surume sonradan eklemek icin):
    python -m src.models.importance --version 1
"""
import argparse
import json
import os
import tempfile
from typing import cast

import mlflow
import pandas as pd
from mlflow import MlflowClient
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.utils import Bunch

from src.features.preprocess import FEATURES, build_preprocessor, model_features

ARTIFACT = "feature_importance.json"
ABLATION_KS = (3, 4, 5, 6, 8, 10, 14)


def feature_importance(model: Pipeline, X: pd.DataFrame, y, n_repeats: int = 20,
                       seed: int = 42) -> list[dict]:
    """Modelin kullandigi her ham ozellik icin ROC-AUC dususu; buyukten kucuge sirali."""
    used = model_features(model)
    X = X[FEATURES]
    # Tek scoring verildiginde Bunch doner; dict yalnizca coklu scoring icindir
    pi = cast(Bunch, permutation_importance(model, X, y, scoring="roc_auc", n_repeats=n_repeats,
                                            random_state=seed, n_jobs=-1))
    stats = {f: (float(m), float(s))
             for f, m, s in zip(FEATURES, pi.importances_mean, pi.importances_std) if f in used}
    total = sum(max(m, 0.0) for m, _ in stats.values()) or 1.0
    rows = [
        {"feature": f, "auc_drop": round(m, 4), "std": round(s, 4),
         "share": round(max(m, 0.0) / total, 4)}
        for f, (m, s) in stats.items()
    ]
    return sorted(rows, key=lambda r: r["auc_drop"], reverse=True)


def ablation(estimator, order: list[str], X_train, y_train, X_test, y_test) -> list[dict]:
    """Onem sirasindaki ilk k ozellikle yeniden egitilen modellerin test metrikleri.

    Modelle ayni on isleme hatti kullanilir; son satir (tum ozellikler) modelin kendisidir.
    """
    out = []
    for k in [k for k in ABLATION_KS if k < len(order)] + [len(order)]:
        feats = order[:k]
        m = Pipeline([("preprocess", build_preprocessor(feats)), ("model", clone(estimator))])
        proba = m.fit(X_train, y_train).predict_proba(X_test)[:, 1]
        out.append({"k": k, "features": feats,
                    "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
                    "f1": round(float(f1_score(y_test, proba >= 0.5)), 4)})
    return out


def build_report(model: Pipeline, X_train, y_train, X_test, y_test, seed: int = 42) -> dict:
    """model: egitilmis Pipeline(preprocess, model)."""
    imp = feature_importance(model, X_test, y_test, seed=seed)
    order = [r["feature"] for r in imp]
    return {
        "method": "permutation_importance",
        "scoring": "roc_auc",
        "n_repeats": 20,
        "n_test_rows": len(X_test),
        "features": model_features(model),
        "excluded_features": [f for f in FEATURES if f not in model_features(model)],
        "baseline_roc_auc": round(float(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])), 4),
        "importance": imp,
        "ablation": ablation(model.named_steps["model"], order, X_train, y_train, X_test, y_test),
    }


def log_report(report: dict, run_id: str | None = None) -> None:
    """Raporu aktif (ya da verilen) MLflow run'ina artifact olarak yazar."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, ARTIFACT)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        if run_id is None:
            mlflow.log_artifact(path)
        else:
            MlflowClient().log_artifact(run_id, path)


def main():
    from mlflow.sklearn import load_model

    from src.models.train import MODEL_NAME, TARGET, TRACKING_URI

    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--version", help="Model surumu")
    g.add_argument("--alias", default="champion")
    args = ap.parse_args()

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    mv = (client.get_model_version(MODEL_NAME, args.version) if args.version
          else client.get_model_version_by_alias(MODEL_NAME, args.alias))
    if mv.run_id is None:
        raise SystemExit(f"v{mv.version} bir MLflow run'ina bagli degil")
    run = client.get_run(mv.run_id)
    model = load_model(f"models:/{MODEL_NAME}/{mv.version}")
    if not isinstance(model, Pipeline):
        raise SystemExit(f"v{mv.version} beklenen sklearn Pipeline degil: {type(model).__name__}")

    batches = run.data.params["data_batches"].split("+")
    train_df = pd.concat([pd.read_csv(f"data/batches/{b}.csv") for b in batches])
    test_df = pd.read_csv("data/batches/test_holdout.csv")
    report = build_report(
        model,
        train_df.drop(columns=[TARGET]), (train_df[TARGET] == "Yes").astype(int),
        test_df.drop(columns=[TARGET]), (test_df[TARGET] == "Yes").astype(int),
        seed=int(run.data.params.get("seed", 42)),
    )
    log_report(report, run_id=mv.run_id)

    print(f"v{mv.version} (baseline AUC {report['baseline_roc_auc']})")
    for r in report["importance"]:
        print(f"  {r['feature']:<17} {r['auc_drop']:+.4f} ± {r['std']:.4f}  {r['share']:6.1%}")
    print("Ablasyon (ilk k ozellik):")
    for a in report["ablation"]:
        print(f"  k={a['k']:<2}  AUC {a['roc_auc']:.4f}  F1 {a['f1']:.4f}")


if __name__ == "__main__":
    main()
