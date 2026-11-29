"""API de inferencia con FastAPI.

    uvicorn app.main:app --reload --port 8000

GET /health  — si el servicio esta arriba y que version de modelo cargo
POST /predict — valida el JSON y corre el pipeline
Swagger queda en /docs
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from app.observability import log_prediction, log_startup, setup_observability
from app.schemas import CustomerFeatures, HealthResponse, PredictResponse
from src.inference.predict import get_model, get_model_version, predict_churn

# Esta funcion sirve para cargar el modelo cuando arranca la API
@asynccontextmanager
async def lifespan(app: FastAPI):
    # si no esta el joblib o su version, mejor fallar al arrancar
    get_model()
    log_startup(get_model_version())
    yield


# version de la API (la del modelo se informa en /health y /predict)
app = FastAPI(title="Customer Churn API", version="1.0", lifespan=lifespan)
# logs con request_id y metricas en /metrics (ver app/observability.py)
setup_observability(app)


# Esta funcion sirve para avisar si el servicio esta arriba y que version de modelo cargo
@app.get("/health", response_model=HealthResponse)
def health():
    try:
        get_model()
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_version=get_model_version(),
        )
    except FileNotFoundError as exc:
        # sin modelo el servicio no esta listo: 503, no 200
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# Esta funcion sirve para recibir un cliente, validarlo y devolver la prediccion de churn
@app.post("/predict", response_model=PredictResponse)
def predict(payload: CustomerFeatures, request: Request):
    try:
        resultado = predict_churn(payload.model_dump())
        log_prediction(request, resultado)
        return resultado
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
