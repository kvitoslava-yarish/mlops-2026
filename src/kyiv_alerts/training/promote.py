import argparse
import os

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient


def main() -> None:
    ap = argparse.ArgumentParser(description="Point a registry alias at a model version")
    ap.add_argument("--model", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--alias", default="champion")
    a = ap.parse_args()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    client = MlflowClient()
    try:
        before = client.get_model_version_by_alias(a.model, a.alias).version
    except MlflowException:
        before = None
    client.set_registered_model_alias(a.model, a.alias, a.version)
    print(f"{a.model}@{a.alias}: v{before} -> v{a.version}")


if __name__ == "__main__":
    main()
