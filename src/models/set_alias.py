import argparse
import json
import os
import urllib.request

import mlflow
from mlflow import MlflowClient

ap = argparse.ArgumentParser()
ap.add_argument("--version", required=True, help="Registry model surumu, ornek: 2")
ap.add_argument("--alias", default="champion")
ap.add_argument("--name", default="telco-churn")
ap.add_argument("--reload", action="store_true",
                help="Alias degistikten sonra API'nin /reload endpoint'ini cagir")
ap.add_argument("--api-url", default=os.getenv("API_URL", "http://localhost:8000"))
args = ap.parse_args()

# Docker'daki API http://mlflow:5000'i okur; yerel sqlite'a yazilan alias arayuze yansimaz
tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
mlflow.set_tracking_uri(tracking_uri)
MlflowClient().set_registered_model_alias(args.name, args.alias, args.version)
print(f"{args.name}@{args.alias} -> version {args.version}  (tracking: {tracking_uri})")

if args.reload:
    req = urllib.request.Request(f"{args.api_url}/reload", method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        body = json.load(r)
    print(f"API yeniden yuklendi: v{body['model_version']}  ({args.api_url})")
    if str(body["model_version"]) != str(args.version):
        print("UYARI: API farkli bir surum yukledi; API ayni MLflow'u mu okuyor? "
              "MLFLOW_TRACKING_URI degerini kontrol et.")
