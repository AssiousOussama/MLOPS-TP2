import os
import secrets
from contextlib import asynccontextmanager
from typing import Literal

import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field

MODEL_URI = os.getenv("MODEL_URI", "models/production_model")


api_key = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: str = Security(api_key)):
    expected = os.getenv("API_KEY", "").strip()
    if not expected:
        raise HTTPException(status_code=503, detail="Authentification non configurée")
    if not key or not secrets.compare_digest(key.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Clé API absente ou invalide",
                            headers={"WWW-Authenticate": "APIKey"})


@asynccontextmanager
async def lifespan(app):
    app.state.model = None
    try:
        app.state.model = mlflow.pyfunc.load_model(MODEL_URI)
        print("Modèle chargé", flush=True)
    except Exception:
        print("Chargement du modèle impossible", flush=True)
    yield
    app.state.model = None


app = FastAPI(title="Telco Churn Prediction API", version="1.0.0",
              description="Prédiction du risque de résiliation avec MLflow", lifespan=lifespan)


class ClientFeatures(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    anciennete_mois: int = Field(ge=0, le=120, description="Ancienneté en mois")
    facture_mensuelle: float = Field(gt=0, le=500, description="Facture mensuelle en euros")
    appels_sav: int = Field(ge=0, le=50, description="Nombre d'appels au SAV")
    type_contrat: Literal["Mensuel", "Un_an", "Deux_ans"]


@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": app.state.model is not None}


@app.post("/predict", dependencies=[Security(require_api_key)])
def predict_churn(client: ClientFeatures):
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="Modèle non disponible")
    data = client.model_dump()
    prediction = int(app.state.model.predict(pd.DataFrame([data]))[0])
    return {"churn_prediction": prediction, "risque": "Eleve" if prediction else "Faible",
            "donnees_recues": data}
