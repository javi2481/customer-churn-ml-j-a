"""Inferencia por consola (y la logica que usa la API).

    python -m src.inference.predict examples/predict_request_valid.json

Carga el joblib y model_metadata.json (los dos de models/), predice churn y arma
prediction / probability / risk_level / model_version.
predict_batch hace lo mismo para un lote (lo usa scripts/score_batch.py).
CHURN si la probabilidad llega al umbral de la metadata (no al 0.5 fijo).
"""

from pathlib import Path

import argparse
import json

import joblib
import pandas as pd

from src.config import FEATURE_COLUMNS, get_metadata_path, get_model_path

# si la metadata no trae umbral, se usa el corte clasico
UMBRAL_POR_DEFECTO = 0.5

# desde aca el riesgo es HIGH (el corte de LOW es el umbral del modelo)
RISK_MEDIUM_MAX = 0.70

_modelo = None
_metadata = None


# Esta funcion sirve para cargar el modelo desde el joblib
def get_model():
    """No recibe nada. Devuelve el Pipeline del joblib (ruta de MODEL_PATH o models/).
    Lo deja en memoria para no leerlo en cada request. Si no esta levanta FileNotFoundError.
    """
    global _modelo
    if _modelo is None:
        ruta = get_model_path()
        if not ruta.exists():
            raise FileNotFoundError(
                f"No esta el modelo en {ruta}. "
                "Corre primero: python -m src.training.train"
            )
        _modelo = joblib.load(ruta)
    return _modelo


# Esta funcion sirve para leer model_metadata.json (version, umbral y linaje del modelo)
def get_metadata():
    """No recibe nada. Devuelve el dict del JSON que dejo el train al lado del joblib.

    Lo deja en memoria. Si el archivo no esta levanta FileNotFoundError.
    """
    global _metadata
    if _metadata is None:
        ruta = get_metadata_path()
        if not ruta.exists():
            raise FileNotFoundError(
                f"No esta model_metadata.json en {ruta}. "
                "Corre primero: python -m src.training.train"
            )
        _metadata = json.loads(ruta.read_text(encoding="utf-8"))
    return _metadata


# Esta funcion sirve para saber que version del modelo esta en models/
def get_model_version():
    """No recibe nada. Devuelve la version (ej. "1") que dice la metadata."""
    return get_metadata()["model_version"]


# Esta funcion sirve para saber desde que probabilidad un cliente cuenta como CHURN
def get_threshold():
    """No recibe nada. Devuelve el umbral de la metadata (0.5 si la metadata no lo trae)."""
    return get_metadata().get("threshold", UMBRAL_POR_DEFECTO)


# Esta funcion sirve para pasar la probabilidad a LOW / MEDIUM / HIGH
def risk_from_probability(probability, umbral):
    """Recibe la probabilidad de churn y el umbral del modelo. Devuelve LOW, MEDIUM o HIGH.

    LOW si no llega al umbral (NO_CHURN), MEDIUM desde el umbral hasta 0.70, HIGH desde 0.70.
    Asi un cliente CHURN nunca sale con riesgo LOW.
    Ejemplo: risk_from_probability(0.25, 0.226) -> "MEDIUM"
    """
    if probability < umbral:
        return "LOW"
    if probability < RISK_MEDIUM_MAX:
        return "MEDIUM"
    return "HIGH"


# Esta funcion sirve para predecir el churn de muchos clientes de una vez
def predict_batch(df: pd.DataFrame) -> list:
    """Recibe un DataFrame con las 19 features (puede traer columnas de mas, como customerID).

    Devuelve una lista de dicts, uno por fila y en el mismo orden, con
    prediction / probability / risk_level / model_version.
    Si falta una feature levanta ValueError; si falta el modelo o la metadata, FileNotFoundError.
    Ejemplo: predict_batch(df_de_100_clientes) -> lista de 100 dicts
    """
    modelo = get_model()

    faltan = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if faltan:
        raise ValueError(f"Faltan features: {faltan}")

    # clase 1 = se va (churn)
    probas = modelo.predict_proba(df[FEATURE_COLUMNS])[:, 1]
    umbral = get_threshold()
    version = get_model_version()

    return [
        {
            "prediction": "CHURN" if proba >= umbral else "NO_CHURN",
            "probability": round(float(proba), 6),
            "risk_level": risk_from_probability(proba, umbral),
            "model_version": version,
        }
        for proba in probas
    ]


# Esta funcion sirve para predecir el churn de un cliente con el pipeline completo
def predict_churn(features: dict) -> dict:
    """Recibe el dict con las 19 features. Devuelve el dict de respuesta de la API.

    Es predict_batch con una sola fila. CHURN si la probabilidad es >= al umbral de la metadata.
    Si falta una feature levanta ValueError; si falta el modelo o la metadata, FileNotFoundError.
    """
    return predict_batch(pd.DataFrame([features]))[0]


# Esta funcion sirve para predecir desde consola a partir de un archivo JSON
def main():
    """Lee de consola la ruta de un JSON con un cliente e imprime la prediccion.
    Ejemplo: python -m src.inference.predict examples/predict_request_valid.json
    """
    parser = argparse.ArgumentParser(description="Predice churn desde un JSON.")
    parser.add_argument(
        "json_path",
        type=Path,
        help="ej. examples/predict_request_valid.json",
    )
    args = parser.parse_args()

    features = json.loads(args.json_path.read_text(encoding="utf-8"))
    resultado = predict_churn(features)
    print(json.dumps(resultado, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
