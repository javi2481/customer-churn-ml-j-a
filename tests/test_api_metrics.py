from prometheus_client import REGISTRY


# Esta funcion sirve para leer el valor actual de una metrica (0 si todavia no existe)
def valor_metrica(nombre, labels):
    valor = REGISTRY.get_sample_value(nombre, labels)
    return valor or 0.0


# Esta funcion sirve para comprobar que /metrics responde en el formato de Prometheus
def test_metrics_responde(client):
    response = client.get("/metrics")

    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]
    assert "ml_predictions_total" in response.text
    assert "ml_prediction_latency_seconds" in response.text


# Esta funcion sirve para comprobar que una prediccion suma al contador y a la latencia
def test_predict_suma_metricas(client, sample_customer):
    # una primera prediccion para saber que version/prediccion sale con este cliente
    data = client.post("/predict", json=sample_customer).json()
    labels = {"model_version": data["model_version"], "prediction": data["prediction"]}
    predicciones_antes = valor_metrica("ml_predictions_total", labels)
    latencias_antes = valor_metrica("ml_prediction_latency_seconds_count", {})

    client.post("/predict", json=sample_customer)

    # el mismo cliente da la misma prediccion: ese contador y la latencia suben en 1
    assert valor_metrica("ml_predictions_total", labels) == predicciones_antes + 1
    assert valor_metrica("ml_prediction_latency_seconds_count", {}) == latencias_antes + 1


# Esta funcion sirve para comprobar las metricas extra: latencia por endpoint, scores y version
def test_metricas_extra(client, sample_customer):
    health_antes = valor_metrica("http_request_duration_seconds_count", {"endpoint": "/health"})
    scores_antes = valor_metrica("ml_prediction_probability_count", {})

    client.get("/health")
    data = client.post("/predict", json=sample_customer).json()

    assert valor_metrica("http_request_duration_seconds_count", {"endpoint": "/health"}) == health_antes + 1
    assert valor_metrica("ml_prediction_probability_count", {}) == scores_antes + 1
    # la version cargada al arrancar queda marcada con 1
    assert valor_metrica("ml_model_info", {"model_version": data["model_version"]}) == 1
    # sin requests en curso el gauge vuelve a 0
    assert valor_metrica("http_requests_in_progress", {}) == 0


# Esta funcion sirve para comprobar que un JSON invalido queda contado como error 422
def test_error_422_queda_contado(client):
    labels = {"endpoint": "/predict", "status": "422"}
    antes = valor_metrica("http_requests_total", labels)

    client.post("/predict", json={"gender": "Otro"})

    assert valor_metrica("http_requests_total", labels) == antes + 1
