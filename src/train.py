from pathlib import Path

import matplotlib.pyplot as plt
import mlflow.sklearn
import pandas as pd
import seaborn as sns
import yaml
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_params(path="params.yaml"):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def build_pipeline(model_params):
    numeric = ["anciennete_mois", "facture_mensuelle", "appels_sav"]
    prep = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(drop="first"), ["type_contrat"]),
    ])
    if model_params["type"] == "logistic_regression":
        clf = LogisticRegression(C=model_params["C"], random_state=42)
    elif model_params["type"] == "random_forest":
        clf = RandomForestClassifier(n_estimators=model_params["n_estimators"],
                                     max_depth=model_params["max_depth"], random_state=42)
    else:
        raise ValueError(f"Modèle non supporté {model_params['type']}")
    return Pipeline([("preprocessor", prep), ("classifier", clf)])


def main():
    params = load_params()
    data = params["data"]
    frame = pd.read_csv(data["path"])
    y = frame.pop("churn")
    x_train, x_test, y_train, y_test = train_test_split(
        frame, y, test_size=data["test_size"], random_state=data["random_state"], stratify=y
    )
    mlflow.set_experiment("Telco-Churn-Prediction")
    with mlflow.start_run() as run:
        mlflow.log_params(data)
        mlflow.log_params(params["model"])
        pipeline = build_pipeline(params["model"]).fit(x_train, y_train)
        pred = pipeline.predict(x_test)
        metrics = dict(accuracy=accuracy_score(y_test, pred),
                       f1_score=f1_score(y_test, pred),
                       roc_auc=roc_auc_score(y_test, pipeline.predict_proba(x_test)[:, 1]))
        mlflow.log_metrics(metrics)
        matrix = confusion_matrix(y_test, pred)
        print(run.info.run_id, metrics, matrix.tolist(), flush=True)
        plt.figure(figsize=(5, 4))
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues")
        plt.title("Matrice de confusion")
        plt.ylabel("Réel")
        plt.xlabel("Prédit")
        plt.tight_layout()
        plt.savefig("confusion_matrix.png")
        plt.close()
        mlflow.log_artifact("confusion_matrix.png")
        mlflow.sklearn.log_model(
            pipeline, "model", signature=infer_signature(x_train, pipeline.predict(x_train)),
            input_example=x_train.iloc[:3],
        )


if __name__ == "__main__":
    main()
