"""Prediction drift: como cambian las predicciones del modelo entre referencia y produccion.

Evidently (drift_report.py) mira si cambiaron los datos de entrada.
Este script mira el efecto de ese cambio sobre lo que predice el modelo.
No mide performance: el lote de produccion no trae Churn (no hay etiquetas).

    python -m monitoring.prediction_drift

Se corre con .venv (el de la API), porque usa el modelo entrenado.
Cuenta CHURN con el umbral de models/model_metadata.json, igual que /predict.
"""

from pathlib import Path

import pandas as pd

from src.config import FEATURE_COLUMNS
from src.inference.predict import get_model, get_threshold, risk_from_probability

# monitoring/ -> raiz del repo
CARPETA_PROYECTO = Path(__file__).resolve().parent.parent
REFERENCE_PATH = CARPETA_PROYECTO / "data" / "raw" / "customer_churn_historical.csv"
CURRENT_PATH = CARPETA_PROYECTO / "data" / "production" / "customer_churn_current.csv"


# Esta funcion sirve para predecir un CSV entero y resumir las predicciones
def resumir_predicciones(path, modelo, umbral):
    """Recibe la ruta del CSV, el modelo y el umbral de CHURN.

    Devuelve un dict con filas, pct_churn (proba >= umbral), prob_media y la fraccion LOW/MEDIUM/HIGH.
    Si el CSV no existe o le faltan columnas levanta el error de pandas.
    """
    df = pd.read_csv(path)
    # TotalCharges puede venir vacio (clientes nuevos)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    X = df[FEATURE_COLUMNS]

    probas = modelo.predict_proba(X)[:, 1]
    riesgos = pd.Series([risk_from_probability(p, umbral) for p in probas])

    return {
        "filas": len(df),
        "pct_churn": (probas >= umbral).mean(),
        "prob_media": probas.mean(),
        "LOW": (riesgos == "LOW").mean(),
        "MEDIUM": (riesgos == "MEDIUM").mean(),
        "HIGH": (riesgos == "HIGH").mean(),
    }


# Esta funcion sirve para comparar las predicciones de referencia contra las de produccion
def main():
    """No recibe nada: carga el modelo y su umbral y muestra la tabla en la consola."""
    modelo = get_model()
    umbral = get_threshold()
    ref = resumir_predicciones(REFERENCE_PATH, modelo, umbral)
    act = resumir_predicciones(CURRENT_PATH, modelo, umbral)

    print(f"Umbral de CHURN: {umbral:.3f}")
    print(f"Referencia: {ref['filas']} filas | Actual: {act['filas']} filas")
    print(f"{'':<22}{'referencia':>12}{'actual':>10}")
    print(f"{'% predicho CHURN':<22}{ref['pct_churn']:>12.1%}{act['pct_churn']:>10.1%}")
    print(f"{'probabilidad media':<22}{ref['prob_media']:>12.3f}{act['prob_media']:>10.3f}")
    for nivel in ["LOW", "MEDIUM", "HIGH"]:
        print(f"{'riesgo ' + nivel:<22}{ref[nivel]:>12.1%}{act[nivel]:>10.1%}")


if __name__ == "__main__":
    main()
