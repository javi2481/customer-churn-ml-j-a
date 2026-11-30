from pathlib import Path

import json

import pytest

# tests/ -> raiz del repo
CARPETA_PROYECTO = Path(__file__).resolve().parent.parent
EJEMPLO_INVALIDO = CARPETA_PROYECTO / "examples" / "predict_request_invalid.json"


# Esta funcion sirve para comprobar que un cliente valido da 200 y los 4 campos con sus tipos
def test_predict_success(client, sample_customer):
    # client.post: manda el cliente como JSON a /predict
    response = client.post("/predict", json=sample_customer)

    assert response.status_code == 200

    data = response.json()

    assert "prediction" in data
    assert "probability" in data
    assert "risk_level" in data
    assert "model_version" in data

    assert isinstance(data["prediction"], str)
    assert isinstance(data["probability"], float)
    assert isinstance(data["risk_level"], str)
    assert isinstance(data["model_version"], str)
    assert 0.0 <= data["probability"] <= 1.0


# Esta funcion sirve para comprobar que el JSON invalido de examples/ devuelve 422
def test_predict_invalid_payload(client):
    # json.loads: lee el archivo y lo pasa a dict
    payload = json.loads(EJEMPLO_INVALIDO.read_text(encoding="utf-8"))

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


# Esta funcion sirve para comprobar que un campo con valor invalido devuelve 422
# parametrize: corre el test una vez por cada (campo, valor invalido)
@pytest.mark.parametrize(
    "campo, valor",
    [
        ("tenure", -1),
        ("MonthlyCharges", "alto"),
        ("Contract", "Weekly"),
        ("InternetService", None),
        ("SeniorCitizen", 2),
    ],
)
def test_invalid_customer_is_rejected(client, sample_customer, campo, valor):
    sample_customer[campo] = valor

    response = client.post("/predict", json=sample_customer)

    assert response.status_code == 422


# Esta funcion sirve para comprobar que si falta un campo devuelve 422
def test_missing_field_is_rejected(client, sample_customer):
    del sample_customer["Contract"]

    response = client.post("/predict", json=sample_customer)

    assert response.status_code == 422


# Esta funcion sirve para comprobar que un JSON vacio devuelve 422
def test_empty_body_is_rejected(client):
    response = client.post("/predict", json={})

    assert response.status_code == 422


# Esta funcion sirve para comprobar que TotalCharges puede venir nulo o no venir (el pipeline lo imputa)
@pytest.mark.parametrize("quitar", [False, True])
def test_total_charges_can_be_missing(client, sample_customer, quitar):
    if quitar:
        del sample_customer["TotalCharges"]
    else:
        sample_customer["TotalCharges"] = None

    response = client.post("/predict", json=sample_customer)

    assert response.status_code == 200
    assert 0.0 <= response.json()["probability"] <= 1.0


# Esta funcion sirve para comprobar que los montos negativos devuelven 422
@pytest.mark.parametrize("campo", ["MonthlyCharges", "TotalCharges"])
def test_negative_charges_are_rejected(client, sample_customer, campo):
    sample_customer[campo] = -10.0

    response = client.post("/predict", json=sample_customer)

    assert response.status_code == 422


# Esta funcion sirve para comprobar que /predict clasifica CHURN con el umbral de la metadata (0.3 vs proba 0.4)
def test_predict_usa_el_umbral_de_la_metadata(client, sample_customer, usar_modelo_falso):
    usar_modelo_falso(0.4, {"model_version": "7", "threshold": 0.3})
    assert client.post("/predict", json=sample_customer).json()["prediction"] == "CHURN"

    usar_modelo_falso(0.4, {"model_version": "7", "threshold": 0.5})
    assert client.post("/predict", json=sample_customer).json()["prediction"] == "NO_CHURN"


# Esta funcion sirve para comprobar que el JSON de /predict trae el request_id (el mismo del header)
def test_predict_devuelve_el_request_id_en_el_json(client, sample_customer):
    response = client.post("/predict", json=sample_customer)
    assert response.status_code == 200
    assert response.json()["request_id"] == response.headers["X-Request-ID"]


# Esta funcion sirve para comprobar los cortes de risk_level en la respuesta de /predict con valores fijos
# (umbral 0.226: LOW abajo del umbral, MEDIUM hasta 0.70, HIGH desde 0.70)
@pytest.mark.parametrize("proba, prediccion, riesgo", [
    (0.20, "NO_CHURN", "LOW"),
    (0.25, "CHURN", "MEDIUM"),
    (0.70, "CHURN", "HIGH"),
])
def test_predict_risk_level_con_valores_fijos(client, usar_modelo_falso, sample_customer, proba, prediccion, riesgo):
    usar_modelo_falso(proba, {"model_version": "1", "threshold": 0.226})

    data = client.post("/predict", json=sample_customer).json()

    assert data["prediction"] == prediccion
    assert data["risk_level"] == riesgo


# Esta funcion sirve para comprobar que sin modelo /predict da 503 (y no 500)
def test_predict_sin_modelo_da_503(sample_customer, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app
    from src.inference import predict

    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "no_existe.joblib"))
    monkeypatch.setattr(predict, "_modelo", None)
    monkeypatch.setattr(predict, "_metadata", None)

    # sin "with": asi no corre el arranque (que fallaria antes de llegar a /predict)
    assert TestClient(app).post("/predict", json=sample_customer).status_code == 503


# Esta clase sirve para simular un pipeline que rechaza los datos (por ejemplo, falta una columna)
class ModeloQueRechaza:
    def predict_proba(self, X):
        raise ValueError("falta una columna")


# Esta funcion sirve para comprobar que si el pipeline rechaza los datos /predict da 422 (y no 500)
def test_predict_valueerror_da_422(client, sample_customer, monkeypatch):
    from src.inference import predict

    monkeypatch.setattr(predict, "_modelo", ModeloQueRechaza())

    assert client.post("/predict", json=sample_customer).status_code == 422
