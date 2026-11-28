"""Observabilidad de la API: logs con request_id.

Esta aparte de main.py para que los endpoints queden igual que antes.
Cada request lleva un request_id y queda en los logs con su duracion
(consigna, Entrega Final - Logging y operacion).
"""

import logging
import time
import uuid

from fastapi import FastAPI, Request

# logs en formato clave=valor para poder buscarlos facil
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("churn_api")


# Esta funcion sirve para darle un request_id a cada request y loguear cuanto tardo
async def log_requests(request: Request, call_next):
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
        raise

    duracion_ms = (time.perf_counter() - inicio) * 1000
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


# Esta funcion sirve para enganchar la observabilidad a la API
def setup_observability(app: FastAPI):
    app.middleware("http")(log_requests)
