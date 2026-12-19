import pytest
from fastapi.testclient import TestClient

from src.app import app

CLIENT = {"anciennete_mois": 2, "facture_mensuelle": 95.5,
          "appels_sav": 4, "type_contrat": "Mensuel"}
HEADERS = {"X-API-Key": "test-only"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("API_KEY", HEADERS["X-API-Key"])
    monkeypatch.setattr("src.app.MODEL_URI", "models/production_model")
    with TestClient(app) as session:
        yield session


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_unauthorized(client, headers):
    response = client.post("/predict", json=CLIENT, headers=headers)
    assert response.status_code == 401
    assert "test-only" not in response.text


def test_missing_configuration(client, monkeypatch):
    monkeypatch.delenv("API_KEY")
    assert client.post("/predict", json=CLIENT, headers=HEADERS).status_code == 503


def test_model_unavailable(monkeypatch):
    monkeypatch.setattr("src.app.MODEL_URI", "./missing-model")
    monkeypatch.setenv("API_KEY", HEADERS["X-API-Key"])
    with TestClient(app) as session:
        assert session.get("/health").json()["model_loaded"] is False
        assert session.post("/predict", json=CLIENT, headers=HEADERS).status_code == 503


@pytest.mark.parametrize("data, prediction, risk", [
    (CLIENT, 1, "Eleve"),
    ({"anciennete_mois": 48, "facture_mensuelle": 45.0,
      "appels_sav": 0, "type_contrat": "Deux_ans"}, 0, "Faible"),
])
def test_prediction(client, data, prediction, risk):
    response = client.post("/predict", json=data, headers=HEADERS)
    assert response.status_code == 200
    assert response.json() == {"churn_prediction": prediction, "risque": risk,
                               "donnees_recues": data}


@pytest.mark.parametrize("invalid", [
    {"facture_mensuelle": -50.0}, {"type_contrat": "Inconnu"},
    {"appels_sav": 51}, {"anciennete_mois": "2"}, {"extra": True},
    {"anciennete_mois": None},
])
def test_predict_validation_error(client, invalid):
    response = client.post("/predict", json={**CLIENT, **invalid}, headers=HEADERS)
    assert response.status_code == 422
