import logging


# Esta funcion sirve para comprobar que cada request recibe su propio request_id
def test_request_id_en_header(client):
    r1 = client.get("/health")
    r2 = client.get("/health")

    assert "X-Request-ID" in r1.headers
    # dos requests distintos no pueden compartir id
    assert r1.headers["X-Request-ID"] != r2.headers["X-Request-ID"]


# Esta funcion sirve para comprobar que /predict deja en el log el request_id y la version del modelo
def test_predict_queda_en_el_log(client, sample_customer, caplog):
    caplog.set_level(logging.INFO, logger="churn_api")

    response = client.post("/predict", json=sample_customer)
    request_id = response.headers["X-Request-ID"]

    assert response.status_code == 200
    assert f"request_id={request_id} prediction=" in caplog.text
    assert "duration_ms=" in caplog.text
    assert f"model_version={response.json()['model_version']}" in caplog.text


# Esta funcion sirve para comprobar que el log de una prediccion dice que version de la app la genero
def test_predict_log_trae_app_version(client, sample_customer, caplog, monkeypatch):
    monkeypatch.setenv("APP_VERSION", "1.0.2")
    caplog.set_level(logging.INFO, logger="churn_api")

    client.post("/predict", json=sample_customer)

    assert "app_version=1.0.2" in caplog.text
