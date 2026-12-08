"""Contratos de entrada/salida con Pydantic.

La entrada es el JSON de examples/ (sin customerID).
La salida lleva prediction, probability, risk_level, model_version y request_id.
"""

from typing import Literal

from pydantic import BaseModel, Field

# valores que aparecen en el CSV historico
Gender = Literal["Female", "Male"]
YesNo = Literal["Yes", "No"]
MultipleLines = Literal["Yes", "No", "No phone service"]
InternetService = Literal["DSL", "Fiber optic", "No"]
InternetAddon = Literal["Yes", "No", "No internet service"]
Contract = Literal["Month-to-month", "One year", "Two year"]
PaymentMethod = Literal[
    "Bank transfer (automatic)",
    "Credit card (automatic)",
    "Electronic check",
    "Mailed check",
]


# Esta clase sirve para validar el JSON de entrada de /predict
class CustomerFeatures(BaseModel):
    """Features del cliente para /predict."""

    gender: Gender
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=72)
    PhoneService: YesNo
    MultipleLines: MultipleLines
    InternetService: InternetService
    OnlineSecurity: InternetAddon
    OnlineBackup: InternetAddon
    DeviceProtection: InternetAddon
    TechSupport: InternetAddon
    StreamingTV: InternetAddon
    StreamingMovies: InternetAddon
    Contract: Contract
    PaperlessBilling: YesNo
    PaymentMethod: PaymentMethod
    MonthlyCharges: float = Field(ge=0)
    # puede venir vacio (clientes nuevos): el pipeline lo imputa con la mediana
    TotalCharges: float | None = Field(default=None, ge=0)


# Esta clase sirve para definir la respuesta de /predict
class PredictResponse(BaseModel):
    prediction: Literal["CHURN", "NO_CHURN"]
    probability: float = Field(ge=0.0, le=1.0)
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    model_version: str
    # el mismo id del header X-Request-ID: con el se busca la prediccion en los logs
    request_id: str


# Esta clase sirve para definir la respuesta de /health (estado y linaje del modelo cargado)
class HealthResponse(BaseModel):
    """status y model_loaded los arma la API, app_version sale de APP_VERSION y el resto de models/model_metadata.json."""

    status: str
    model_loaded: bool
    # version de la aplicacion (la imagen publicada en GHCR); "dev" en un build local
    app_version: str
    model_version: str | None = None
    alias: str | None = None
    run_id: str | None = None
    git_commit: str | None = None
    dataset_md5: str | None = None
    threshold: float | None = None
    trained_at: str | None = None
