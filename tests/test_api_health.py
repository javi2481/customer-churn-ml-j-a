import json
import shutil

from fastapi.testclient import TestClient

from app.main import app
from src.config import get_metadata_path, get_model_path
from src.inference import predict

CLAVES_LINAJE = [
    "model_version", "alias", "run_id", "git_commit", "dataset_md5", "threshold", "trained_at",
]


# Esta funcion sirve para comprobar que /health responde ok y trae el linaje del modelo de la metadata
def test_health(client):
    # client.get: le pega a /health como si fuera un navegador
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()
    metadata = json.loads(get_metadata_path().read_text(encoding="utf-8"))

    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    # todo el linaje sale de model_metadata.json, no de valores fijos
    for clave in CLAVES_LINAJE:
        assert data[clave] == metadata[clave]


# Esta funcion sirve para comprobar que /health muestra el linaje de otra metadata (no uno fijo)
def test_health_refleja_la_metadata_cargada(client, monkeypatch):
    otra = {
        "model_version": "9", "alias": "candidate", "run_id": "abc123", "git_commit": "deadbeef",
        "dataset_md5": "0f0f", "threshold": 0.31, "trained_at": "2026-01-01T00:00:00+00:00",
    }
    monkeypatch.setattr(predict, "_metadata", otra)

    data = client.get("/health").json()

    for clave in CLAVES_LINAJE:
        assert data[clave] == otra[clave]


# Esta funcion sirve para comprobar que sin model_metadata.json /health da 503 y no 500
def test_health_sin_metadata_da_503(tmp_path, monkeypatch):
    # carpeta con el joblib pero sin metadata
    shutil.copy(get_model_path(), tmp_path / "churn_pipeline.joblib")
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "churn_pipeline.joblib"))
    monkeypatch.setattr(predict, "_modelo", None)
    monkeypatch.setattr(predict, "_metadata", None)

    # sin "with": no corre el lifespan (que justamente falla si falta la metadata)
    response = TestClient(app).get("/health")

    assert response.status_code == 503
    assert "model_metadata.json" in response.json()["detail"]


# Esta funcion sirve para comprobar que sin modelo /health tambien da 503
def test_health_sin_modelo_da_503(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "no_existe.joblib"))
    monkeypatch.setattr(predict, "_modelo", None)
    monkeypatch.setattr(predict, "_metadata", None)

    assert TestClient(app).get("/health").status_code == 503


# Esta funcion sirve para comprobar que /health dice que version de la aplicacion (imagen) esta corriendo
def test_health_trae_app_version(client, monkeypatch):
    monkeypatch.setenv("APP_VERSION", "1.0.2")

    assert client.get("/health").json()["app_version"] == "1.0.2"
