"""Observabilidad de la API: logs con request_id y metricas para Prometheus.

Esta aparte de main.py para que los endpoints queden igual que antes.
Cada request lleva un request_id y queda en los logs con su duracion
(consigna, Entrega Final - Logging y operacion).
Las metricas salen en GET /metrics (Clase 15, Prometheus y Grafana).
"""

import logging
import time
import uuid

from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

# logs en formato clave=valor para poder buscarlos facil
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("churn_api")

# metricas de Prometheus: pocos labels y de baja cardinalidad
# (nunca request_id como label, Clase 15)
PREDICTIONS = Counter(
    "ml_predictions_total",
    "Predicciones hechas por la API",
    ["model_version", "prediction"],
)
LATENCY = Histogram(
    "ml_prediction_latency_seconds",
    "Cuanto tarda /predict en responder",
)
HTTP_REQUESTS = Counter(
    "http_requests_total",
    "Requests recibidos por endpoint y status",
    ["endpoint", "status"],
)

# rutas que contamos con su nombre; el resto va como "otro"
# para que un path inventado no cree una serie nueva en Prometheus
ENDPOINTS_CONOCIDOS = ("/health", "/predict", "/docs", "/openapi.json")


# Esta funcion sirve para darle un request_id a cada request y loguear cuanto tardo
async def log_requests(request: Request, call_next):
    # Prometheus pide /metrics cada pocos segundos: no lo logueamos ni contamos
    if request.url.path == "/metrics":
        return await call_next(request)

    endpoint = request.url.path
    if endpoint not in ENDPOINTS_CONOCIDOS:
        endpoint = "otro"

    request_id = str(uuid.uuid4())
    # lo guardamos para que /predict lo use en su propio log
    request.state.request_id = request_id
    inicio = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception:
        duracion_ms = (time.perf_counter() - inicio) * 1000
        logger.exception(
            "request_id=%s method=%s path=%s status=500 duration_ms=%.1f",
            request_id, request.method, request.url.path, duracion_ms,
        )
        HTTP_REQUESTS.labels(endpoint=endpoint, status="500").inc()
        raise

    duracion = time.perf_counter() - inicio
    duracion_ms = duracion * 1000
    HTTP_REQUESTS.labels(endpoint=endpoint, status=str(response.status_code)).inc()
    # solo predicciones que salieron bien: un 422 tarda casi nada y bajaria el p95
    if endpoint == "/predict" and response.status_code == 200:
        LATENCY.observe(duracion)

    logger.info(
        "request_id=%s method=%s path=%s status=%s duration_ms=%.1f",
        request_id, request.method, request.url.path,
        response.status_code, duracion_ms,
    )
    # el cliente tambien recibe el id, asi puede buscar su request en los logs
    response.headers["X-Request-ID"] = request_id
    return response


# Esta funcion sirve para dejar en el log el resultado de una prediccion
def log_prediction(request: Request, resultado: dict):
    logger.info(
        "request_id=%s prediction=%s probability=%s model_version=%s",
        request.state.request_id, resultado["prediction"],
        resultado["probability"], resultado["model_version"],
    )
    PREDICTIONS.labels(
        model_version=resultado["model_version"],
        prediction=resultado["prediction"],
    ).inc()


# Esta funcion sirve para devolver las metricas en el formato que lee Prometheus
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# Esta funcion sirve para enganchar la observabilidad a la API
def setup_observability(app: FastAPI):
    app.middleware("http")(log_requests)
    # fuera de Swagger: es para Prometheus, no para los usuarios de la API
    app.add_api_route("/metrics", metrics, methods=["GET"], include_in_schema=False)
