"""Champion alias'ini baska bir model surumune tasir ve API'yi yeniler (surum gecisi / geri donus).

    python -m src.models.set_alias --list         # surumleri ve alias'lari goster
    python -m src.models.set_alias --version 2    # champion -> v2, sonra API /reload

Hangi MLflow'a yazilir: --tracking-uri > MLFLOW_TRACKING_URI > calisiyorsa Docker'daki MLflow
(http://localhost:5000) > yerel sqlite:///mlflow.db. Docker'daki API yerel dosyayi okumaz; oraya
yazilan alias arayuze yansimaz.
"""
import argparse
import json
import os
import urllib.request

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

DOCKER_URI = "http://localhost:5000"
LOCAL_URI = "sqlite:///mlflow.db"


def docker_mlflow_running() -> bool:
    try:
        with urllib.request.urlopen(f"{DOCKER_URI}/health", timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


def resolve_tracking_uri(explicit: str | None = None) -> str:
    uri = explicit or os.getenv("MLFLOW_TRACKING_URI")
    if uri:
        return uri
    return DOCKER_URI if docker_mlflow_running() else LOCAL_URI


def list_versions(client: MlflowClient, name: str) -> list[str]:
    """Surumleri run adi, ROC-AUC ve alias'lariyla yazdirir; surum numaralarini dondurur."""
    aliases = client.get_registered_model(name).aliases
    versions = sorted(client.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version))
    for v in versions:
        info = ""
        if v.run_id:
            run = client.get_run(v.run_id)
            auc = run.data.metrics.get("roc_auc")
            info = f"{run.info.run_name}  AUC {auc:.4f}" if auc is not None else f"{run.info.run_name}"
        marks = ", ".join(a for a, ver in aliases.items() if str(ver) == str(v.version))
        print(f"  v{v.version}  {info}" + (f"  <- {marks}" if marks else ""))
    return [str(v.version) for v in versions]


def reload_api(api_url: str) -> str | None:
    """API'nin yukledigi surumu dondurur; API'ye ulasilamazsa None."""
    req = urllib.request.Request(f"{api_url}/reload", method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return str(json.load(r)["model_version"])
    except OSError as e:
        print(f"UYARI: API yenilenemedi ({api_url}): {e}")
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--version", help="Registry model surumu, ornek: 2")
    what.add_argument("--list", action="store_true", help="Surumleri listele, degisiklik yapma")
    ap.add_argument("--alias", default="champion")
    ap.add_argument("--name", default="telco-churn")
    ap.add_argument("--tracking-uri", help="MLflow adresi (varsayilan: otomatik)")
    ap.add_argument("--reload", action=argparse.BooleanOptionalAction, default=True,
                    help="Alias degistikten sonra API'nin /reload endpoint'ini cagir")
    ap.add_argument("--api-url", default=os.getenv("API_URL", "http://localhost:8000"))
    args = ap.parse_args(argv)

    uri = resolve_tracking_uri(args.tracking_uri)
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    print(f"MLflow: {uri}")

    if args.list:
        list_versions(client, args.name)
        return 0

    try:
        client.get_model_version(args.name, args.version)
    except MlflowException as e:
        print(f"HATA: {args.name} v{args.version} bulunamadi: {e.message}")
        return 1
    client.set_registered_model_alias(args.name, args.alias, args.version)
    print(f"{args.name}@{args.alias} -> v{args.version}")

    if args.reload:
        loaded = reload_api(args.api_url)
        if loaded is None:
            return 1
        print(f"API yeniden yuklendi: v{loaded}  ({args.api_url})")
        # API yalnizca MODEL_ALIAS'i (champion) okur; challenger degisince surumun ayni kalmasi normaldir
        if args.alias == "champion" and loaded != args.version:
            print("UYARI: API farkli bir surum yukledi; API baska bir MLflow'u okuyor olabilir.")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
