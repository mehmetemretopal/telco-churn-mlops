import argparse
import os
import subprocess

import mlflow
import pandas as pd
import yaml
from mlflow.models import infer_signature
from mlflow.sklearn import log_model as log_sklearn_model
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.features.preprocess import FEATURES, build_preprocessor
from src.models.importance import build_report, log_report

with open("configs/params.yaml") as f:
    CFG = yaml.safe_load(f)
TARGET = CFG["split"]["target"]
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI","sqlite:///mlflow.db")
EXPERIMENT = "telco-churn"
MODEL_NAME = "telco-churn"
BASE_TRUSTED_TYPES = [
    "numpy.dtype",
    "src.features.preprocess.clean",
    "src.features.preprocess.fill_total_charges",
]
EXCLUDED = CFG.get("features", {}).get("exclude", [])
#random forest karar ağaçlarından oluşur; skops'un modeli yükleyebilmesi için Tree tipine güvenilmesi gerekir
EXTRA_TRUSTED_TYPES = {"random_forest": ["sklearn.tree._tree.Tree"]}


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (subprocess.CalledProcessError, OSError):
        return "unknown"


def make_model(model_type: str, seed: int):
    p = CFG["train"][model_type]
    if model_type == "logistic_regression":
        return LogisticRegression(class_weight="balanced", random_state=seed, **p)
    if model_type == "random_forest":
        return RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=-1, **p)
    raise ValueError(f"Bilinmeyen model: {model_type}")


def main():
    ap = argparse.ArgumentParser()
    #hangi veri ile eğitildiğini belirler
    ap.add_argument("--batches", nargs="+", default=["batch_1"])
    ap.add_argument("--model-type", default=CFG["train"]["model_type"])
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--register", action="store_true", help="Modeli registry'ye kaydet")
    args = ap.parse_args()

    seed = CFG["train"]["seed"]
    train_df = pd.concat([pd.read_csv(f"data/batches/{b}.csv") for b in args.batches])
    test_df = pd.read_csv("data/batches/test_holdout.csv")

    X_train, y_train = train_df.drop(columns=[TARGET]), (train_df[TARGET] == "Yes").astype(int)
    X_test, y_test = test_df.drop(columns=[TARGET]), (test_df[TARGET] == "Yes").astype(int)

    ##modelin eğitildiği pipeline
    model = Pipeline([
        ("preprocess", build_preprocessor([f for f in FEATURES if f not in EXCLUDED])),
        ("model", make_model(args.model_type, seed)),
    ])

    #MLFlow
    mlflow.set_tracking_uri(TRACKING_URI)
    #aktif experiment e yeni geleni ekleyecek
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_params({
            "model_type": args.model_type,
            "data_batches": "+".join(args.batches),
            "n_train_rows": len(train_df),
            "n_test_rows": len(test_df),
            "seed": seed,
            "excluded_features": ",".join(EXCLUDED) or "none",
            **CFG["train"][args.model_type],
        })
        mlflow.set_tags({"git_commit": git_commit()})

        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, proba),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "accuracy": accuracy_score(y_test, pred),
        }
        mlflow.log_metrics(metrics)
        # Ozellik onemi + ablasyon: API /importance ve arayuzdeki tablo bunu okur
        log_report(build_report(model, X_train, y_train, X_test, y_test, seed=seed))
    #signature :  Modelin çalışmak için hangi veri tiplerini beklediğini ve sonuç olarak ne üreteceğini açıklar.
        signature = infer_signature(X_train, pred)
        trusted = BASE_TRUSTED_TYPES + EXTRA_TRUSTED_TYPES.get(args.model_type, [])
        
        ##Eğitilmiş ve doğrulanmış bir modelin, ekip içinde paylaşılabilmesi ve canlı sistemlere dağıtılabilmesi için merkezi bir depoya (Model Registry) versiyonlanarak kaydedilmesidir.
        
        log_sklearn_model(
    model,
    name="model",
    signature=signature,
    skops_trusted_types=trusted,
    registered_model_name=MODEL_NAME if args.register else None,
)
        print({k: round(v, 4) for k, v in metrics.items()})


if __name__ == "__main__":
    main()