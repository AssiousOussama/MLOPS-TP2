"""Promouvoir un run explicitement choisi après comparaison."""
import sys

import mlflow
from mlflow import MlflowClient


def main(run_id):
    client = MlflowClient()
    run = client.get_run(run_id)
    if run.info.status != "FINISHED" or run.data.params.get("version_tag") != "v2":
        raise ValueError("Run terminé sur v2 requis")
    name = "churn-predictor"
    version = mlflow.register_model(f"runs:/{run_id}/model", name)
    client.set_registered_model_alias(name, "production", version.version)
    saved = client.get_model_version_by_alias(name, "production")
    assert saved.run_id == run_id
    print(name, saved.version, "@production", saved.run_id)


if __name__ == "__main__":
    main(sys.argv[1])
