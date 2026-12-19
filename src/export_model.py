from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.models import Model


def main():
    client = MlflowClient()
    version = client.get_model_version_by_alias("churn-predictor", "production")
    uri = f"models:/churn-predictor/{version.version}"
    model = mlflow.sklearn.load_model(uri)
    signature = Model.load(f"runs:/{version.run_id}/model").signature
    target = Path("models/production_model")
    target.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / "export"
        mlflow.sklearn.save_model(model, str(staged), signature=signature)
        mlflow.sklearn.load_model(str(staged))
        if target.exists():
            shutil.rmtree(target)
        staged.rename(target)
    print(uri, version.run_id, "->", target)


if __name__ == "__main__":
    main()
