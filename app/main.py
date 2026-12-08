"""API de inferencia con FastAPI.

    uvicorn app.main:app --reload --port 8000

GET /        — pagina de inicio (app/static/index.html), fuera de Swagger
GET /health  — si el servicio esta arriba y el linaje del modelo cargado (version, run, commit, umbral)
POST /predict — valida el JSON y corre el pipeline
Swagger queda en /docs
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from app.observability import guardar_request, log_prediction, log_startup, setup_observability
from app.schemas import CustomerFeatures, HealthResponse, PredictResponse
from src.config import get_app_version
from src.inference.predict import get_metadata, get_model, predict_churn

# Esta funcion sirve para cargar el modelo y su metadata cuando arranca la API
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Corre una vez al arrancar la API: carga el joblib y model_metadata.json y loguea la version.
    Si falta alguno levanta FileNotFoundError y la API no arranca (mejor que arrancar rota).
    """
    get_model()
    metadata = get_metadata()
    log_startup(metadata["model_version"])
    yield


# version de la API = version de la imagen (APP_VERSION); asi tambien la muestra Swagger.
# La del modelo se informa en /health y /predict
app = FastAPI(title="Customer Churn API", version=get_app_version(), lifespan=lifespan)
# logs con request_id y metricas en /metrics (ver app/observability.py)
setup_observability(app)


# pagina de inicio: un HTML que explica el proyecto y lleva a los endpoints
LANDING = Path(__file__).parent / "static" / "index.html"


# Esta funcion sirve para mostrar la pagina de inicio cuando alguien entra a la raiz
@app.get("/", include_in_schema=False)
def landing():
    """Devuelve app/static/index.html. Queda fuera de Swagger: no es parte del contrato de la API."""
    return FileResponse(LANDING, media_type="text/html")


# Esta funcion sirve para avisar si el servicio esta arriba y de que corrida sale el modelo
@app.get("/health", response_model=HealthResponse)
def health():
    """Devuelve status, model_loaded y el linaje de model_metadata.json.

    Si falta el modelo o la metadata responde 503 con el detalle.
    """
    try:
        get_model()
        # HealthResponse se queda solo con los campos que declara (el resto de la metadata no sale)
        return HealthResponse(status="ok", model_loaded=True, app_version=get_app_version(), **get_metadata())
    except FileNotFoundError as exc:
        # sin modelo o sin metadata el servicio no esta listo: 503, no 200
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# Esta funcion sirve para recibir un cliente, validarlo y devolver la prediccion de churn
@app.post("/predict", response_model=PredictResponse)
def predict(payload: CustomerFeatures, request: Request):
    """Recibe el JSON del cliente (ya validado por CustomerFeatures) y devuelve la prediccion
    con su request_id (el mismo del header X-Request-ID y de los logs).
    Deja el resultado en el log, en las metricas y, si REQUEST_LOG_PATH esta, en el JSONL.
    Sin modelo o metadata responde 503; si falta una feature, 422.
    """
    try:
        features = payload.model_dump()
        resultado = predict_churn(features)
        log_prediction(request, resultado)
        guardar_request(request, features, resultado)
        return {**resultado, "request_id": request.state.request_id}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
