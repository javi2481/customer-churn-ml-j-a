"""Observabilidad de la API: logs con request_id y metricas para Prometheus.

Esta aparte de main.py para que los endpoints queden igual que antes.
Cada request lleva un request_id y queda en los logs con su duracion
(consigna, Entrega Final - Logging y operacion).
Las metricas salen en GET /metrics (Clase 15, Prometheus y Grafana).
Si REQUEST_LOG_PATH esta definida, cada /predict tambien se guarda en un JSONL
(features + resultado, sin customerID) para comparar con el historico en el drift.
"""

import asyncio
import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from src.config import get_app_version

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
# buckets mas finos que los de fabrica: una prediccion tarda ~10 ms
# y con buckets 10ms/25ms el p95 sale muy impreciso
BUCKETS_LATENCIA = (0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.25, 0.5, 1, 2.5)
LATENCY = Histogram(
    "ml_prediction_latency_seconds",
    "Cuanto tarda /predict en responder",
    buckets=BUCKETS_LATENCIA,
)
HTTP_REQUESTS = Counter(
    "http_requests_total",
    "Requests recibidos por endpoint y status",
    ["endpoint", "status"],
)
HTTP_LATENCY = Histogram(
    "http_request_duration_seconds",
    "Cuanto tarda cada endpoint en responder",
    ["endpoint"],
    buckets=BUCKETS_LATENCIA,
)
IN_PROGRESS = Gauge(
    "http_requests_in_progress",
    "Requests que la API esta atendiendo ahora mismo",
)
# distribucion de scores (Clase 15): si se corre mucho puede ser drift
PROBABILITY = Histogram(
    "ml_prediction_probability",
    "Probabilidad de churn que devuelve el modelo",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
# vale 1 para la version cargada: asi Grafana muestra que modelo esta en produccion
MODEL_INFO = Gauge(
    "ml_model_info",
    "Version del modelo cargado en la API",
    ["model_version"],
)

# rutas que contamos con su nombre; el resto va como "otro"
# para que un path inventado no cree una serie nueva en Prometheus
ENDPOINTS_CONOCIDOS = ("/", "/health", "/predict", "/docs", "/openapi.json")

# solo para experimentos del video: segundos extra que tarda cada /predict
# (por ejemplo SIMULATED_DELAY=0.6 hace saltar la alerta de latencia). Por defecto 0
SIMULATED_DELAY = float(os.getenv("SIMULATED_DELAY", "0"))


# Esta funcion sirve para darle un request_id a cada request y loguear cuanto tardo
async def log_requests(request: Request, call_next):
    # Prometheus pide /metrics cada pocos segundos: no lo logueamos ni contamos
    """Middleware: recibe cada request y la funcion que lo atiende. Devuelve la respuesta con el header X-Request-ID.
    Le pone un request_id, mide cuanto tarda, suma las metricas y deja una linea en el log.
    Si el endpoint explota, loguea el error con status 500 y lo vuelve a lanzar. /metrics no se cuenta.
    """
    if request.url.path == "/metrics":
        return await call_next(request)

    endpoint = request.url.path
    if endpoint not in ENDPOINTS_CONOCIDOS:
        endpoint = "otro"

    request_id = str(uuid.uuid4())
    # lo guardamos para que /predict lo use en su propio log
    request.state.request_id = request_id
    inicio = time.perf_counter()
    IN_PROGRESS.inc()

    try:
        if endpoint == "/predict" and SIMULATED_DELAY > 0:
            await asyncio.sleep(SIMULATED_DELAY)
        response = await call_next(request)
    except Exception:
        duracion_ms = (time.perf_counter() - inicio) * 1000
        logger.exception(
            "request_id=%s method=%s path=%s status=500 duration_ms=%.1f",
            request_id, request.method, request.url.path, duracion_ms,
        )
        HTTP_REQUESTS.labels(endpoint=endpoint, status="500").inc()
        raise
    finally:
        # se resta siempre, haya salido bien o con error
        IN_PROGRESS.dec()

    duracion = time.perf_counter() - inicio
    duracion_ms = duracion * 1000
    HTTP_REQUESTS.labels(endpoint=endpoint, status=str(response.status_code)).inc()
    HTTP_LATENCY.labels(endpoint=endpoint).observe(duracion)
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
    """Recibe el request (para el request_id) y el resultado de predict_churn. No devuelve nada.
    Escribe una linea en el log y suma la prediccion y su probabilidad a las metricas de Prometheus.
    """
    logger.info(
        "request_id=%s prediction=%s probability=%s model_version=%s app_version=%s",
        request.state.request_id, resultado["prediction"],
        resultado["probability"], resultado["model_version"], get_app_version(),
    )
    PREDICTIONS.labels(
        model_version=resultado["model_version"],
        prediction=resultado["prediction"],
    ).inc()
    PROBABILITY.observe(resultado["probability"])


# Esta funcion sirve para guardar cada prediccion en un archivo JSONL (para medir drift con datos reales)
def guardar_request(request: Request, features: dict, resultado: dict):
    """Recibe el request, las 19 features validadas y el resultado de predict_churn.

    Si la variable REQUEST_LOG_PATH no esta, no hace nada (apagado por defecto).
    Si esta, agrega una linea JSON al final del archivo (crea la carpeta si hace falta).
    Si no se puede escribir (sin permiso, disco lleno) deja un error en el log y sigue:
    el JSONL es opcional y no puede tirar abajo la prediccion.
    No guarda customerID: las features ya vienen validadas por CustomerFeatures, que no lo tiene.
    Ejemplo de linea: {"timestamp": "...", "request_id": "...", "gender": "Male", ..., "prediction": "CHURN"}
    """
    ruta = os.getenv("REQUEST_LOG_PATH")
    if not ruta:
        return

    registro = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request.state.request_id,
        **features,
        **resultado,
    }
    ruta = Path(ruta)
    try:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        with ruta.open("a", encoding="utf-8") as archivo:
            archivo.write(json.dumps(registro, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.error("request_id=%s no se pudo escribir REQUEST_LOG_PATH=%s: %s", registro["request_id"], ruta, exc)


# Esta funcion sirve para dejar en el log y en las metricas que version de modelo arranco
def log_startup(model_version: str):
    """Recibe la version del modelo cargado. No devuelve nada.
    Lo deja en el log y pone ml_model_info{model_version=...} en 1 para que Grafana muestre que modelo esta en uso.
    """
    logger.info("startup ok model_version=%s app_version=%s", model_version, get_app_version())
    MODEL_INFO.labels(model_version=model_version).set(1)


# Esta funcion sirve para devolver las metricas en el formato que lee Prometheus
def metrics():
    """No recibe nada. Devuelve todas las metricas en texto plano, el formato que lee Prometheus."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# Esta funcion sirve para enganchar la observabilidad a la API
def setup_observability(app: FastAPI):
    """Recibe la app de FastAPI. No devuelve nada.
    Le agrega el middleware de logs y metricas y la ruta GET /metrics (fuera de Swagger).
    """
    app.middleware("http")(log_requests)
    # fuera de Swagger: es para Prometheus, no para los usuarios de la API
    app.add_api_route("/metrics", metrics, methods=["GET"], include_in_schema=False)
