"""Columnas y rutas que comparten el train, la API y el monitoreo.

Solo usa os y pathlib (nada de sklearn), asi tambien se puede
importar desde .venv-monitoring.
"""

from pathlib import Path

import os

# src/ -> raiz del repo
CARPETA_PROYECTO = Path(__file__).resolve().parent.parent
MODEL_PATH_DEFAULT = CARPETA_PROYECTO / "models" / "churn_pipeline.joblib"

# datos versionados con DVC (se bajan con dvc pull)
# historico con Churn: entrena el modelo y es la referencia del drift
CSV_PATH = CARPETA_PROYECTO / "data" / "raw" / "customer_churn_historical.csv"
# lote "de produccion" sin Churn: se compara contra el historico para el drift
PRODUCCION_CSV = CARPETA_PROYECTO / "data" / "production" / "customer_churn_current.csv"
# lote del curso para el scoring por lote
SCORING_CSV = CARPETA_PROYECTO / "data" / "scoring" / "scoring_batch.csv"
# lo que generan los scripts (no se sube a Git)
REPORTS_DIR = CARPETA_PROYECTO / "reports"

# el modelo tiene que detectar al menos 3 de cada 4 clientes que se van
RECALL_MINIMO = 0.75

# estas 4 son numericas (SeniorCitizen es 0/1 pero el preprocessor la escala)
NUMERICAS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

# las otras 15, en el orden del CSV
CATEGORICAS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

# columnas de X en el train, en el orden del CSV (sin customerID ni Churn)
FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


# Esta funcion sirve para saber donde esta el joblib (env MODEL_PATH o models/ por defecto)
def get_model_path():
    """No recibe nada. Devuelve un Path: MODEL_PATH si esta definida, si no models/churn_pipeline.joblib."""
    ruta = os.getenv("MODEL_PATH")
    if ruta:
        return Path(ruta)
    return MODEL_PATH_DEFAULT


# Esta funcion sirve para saber que version de la aplicacion (imagen) esta corriendo
def get_app_version():
    """No recibe nada. Devuelve APP_VERSION, que el release pone en la imagen (ej. "1.0.2").

    En un build local o en los tests no esta definida: devuelve "dev".
    La version del modelo es otra cosa: sale de model_metadata.json.
    """
    return os.getenv("APP_VERSION", "dev")


# Esta funcion sirve para saber donde esta model_metadata.json (al lado del joblib)
def get_metadata_path():
    """No recibe nada. Devuelve el Path de model_metadata.json, en la misma carpeta que el joblib."""
    return get_model_path().parent / "model_metadata.json"
