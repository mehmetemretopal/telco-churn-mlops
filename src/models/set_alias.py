import argparse
import os

import mlflow
from mlflow import MlflowClient

ap = argparse.ArgumentParser()
ap.add_argument("--version", required=True, help="Registry model surumu, ornek: 2")
ap.add_argument("--alias", default="champion")
ap.add_argument("--name", default="telco-churn")
args = ap.parse_args()

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
MlflowClient().set_registered_model_alias(args.name, args.alias, args.version)
print(f"{args.name}@{args.alias} -> version {args.version}")