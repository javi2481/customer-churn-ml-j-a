"""Tests del log de requests en JSONL (REQUEST_LOG_PATH), para medir drift con datos reales."""

import json

import pandas as pd

from src.config import FEATURE_COLUMNS


# Esta funcion sirve para comprobar que con REQUEST_LOG_PATH cada /predict deja una linea JSON
def test_predict_deja_una_linea_en_el_log(client, sample_customer, monkeypatch, tmp_path):
    ruta = tmp_path / "logs" / "requests.jsonl"
    monkeypatch.setenv("REQUEST_LOG_PATH", str(ruta))

    # customerID viene de mas en el JSON: no tiene que quedar guardado
    response = client.post("/predict", json={**sample_customer, "customerID": "1234-ABCD"})
    assert response.status_code == 200

    lineas = ruta.read_text(encoding="utf-8").splitlines()
    assert len(lineas) == 1
    registro = json.loads(lineas[0])
    assert set(FEATURE_COLUMNS) <= set(registro)
    assert "customerID" not in registro
    assert registro["request_id"] == response.headers["X-Request-ID"]
    assert registro["model_version"] == response.json()["model_version"]
    assert registro["prediction"] == response.json()["prediction"]


# Esta funcion sirve para comprobar que sin REQUEST_LOG_PATH no se crea ningun archivo
def test_sin_variable_no_se_guarda_nada(client, sample_customer, monkeypatch, tmp_path):
    monkeypatch.delenv("REQUEST_LOG_PATH", raising=False)
    monkeypatch.chdir(tmp_path)

    assert client.post("/predict", json=sample_customer).status_code == 200
    assert list(tmp_path.iterdir()) == []


# Esta funcion sirve para comprobar que el log se puede leer con pandas (como lo leeria el drift)
def test_log_se_lee_con_pandas(client, sample_customer, monkeypatch, tmp_path):
    ruta = tmp_path / "requests.jsonl"
    monkeypatch.setenv("REQUEST_LOG_PATH", str(ruta))

    for _ in range(3):
        client.post("/predict", json=sample_customer)

    df = pd.read_json(ruta, lines=True)
    assert len(df) == 3
    assert df[FEATURE_COLUMNS].shape == (3, 19)


# Esta funcion sirve para comprobar que si el log no se puede escribir la prediccion sale igual
def test_log_no_escribible_no_rompe_predict(client, sample_customer, monkeypatch, tmp_path):
    # la "carpeta" del log es un archivo: no se puede crear adentro
    archivo = tmp_path / "soy_un_archivo"
    archivo.write_text("x")
    monkeypatch.setenv("REQUEST_LOG_PATH", str(archivo / "requests.jsonl"))

    response = client.post("/predict", json=sample_customer)

    assert response.status_code == 200
    assert response.json()["prediction"] in ("CHURN", "NO_CHURN")
