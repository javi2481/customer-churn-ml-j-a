"""Scoring por lote: predice churn para todos los clientes de un CSV, sin levantar la API.

Toma data/scoring/scoring_batch.csv (100 clientes nuevos, versionado con DVC)
y escribe reports/scoring/predicciones.csv con customerID + prediction / probability /
risk_level / model_version. Usa el mismo modelo y umbral que la API (models/).

    python -m scripts.score_batch
    python -m scripts.score_batch --input otro_lote.csv --output reports/otro.csv

Se corre con .venv (el de la API). Necesita dvc pull antes.
"""

import argparse
from pathlib import Path

import pandas as pd

from src.data import load_data
from src.inference.predict import predict_batch

# scripts/ -> raiz del repo
CARPETA_PROYECTO = Path(__file__).resolve().parent.parent
SCORING_CSV = CARPETA_PROYECTO / "data" / "scoring" / "scoring_batch.csv"
SALIDA_CSV = CARPETA_PROYECTO / "reports" / "scoring" / "predicciones.csv"


# Esta funcion sirve para predecir todo el lote y dejar el customerID al lado de cada prediccion
def puntuar_lote(df: pd.DataFrame) -> pd.DataFrame:
    """Recibe el lote (con customerID y las 19 features). Devuelve un DataFrame con
    customerID, prediction, probability, risk_level y model_version, una fila por cliente.

    Si falta una feature levanta ValueError (y no se predice nada).
    """
    predicciones = pd.DataFrame(predict_batch(df))
    predicciones.insert(0, "customerID", df["customerID"].tolist())
    return predicciones


# Esta funcion sirve para correr el scoring desde consola
def main(args=None):
    """Recibe los argumentos de consola (--input, --output); args sirve para llamarla desde los tests.
    Escribe el CSV de salida e imprime cuantos clientes se puntuaron.
    Si falta una feature levanta ValueError antes de escribir nada.
    """
    parser = argparse.ArgumentParser(description="Predice churn para un CSV de clientes.")
    parser.add_argument("--input", type=Path, default=SCORING_CSV)
    parser.add_argument("--output", type=Path, default=SALIDA_CSV)
    args = parser.parse_args(args)

    # load_data pasa TotalCharges vacio a NaN (igual que en el train)
    salida = puntuar_lote(load_data(args.input))

    # se escribe solo si el lote entero salio bien
    args.output.parent.mkdir(parents=True, exist_ok=True)
    salida.to_csv(args.output, index=False)
    print(f"{len(salida)} clientes puntuados -> {args.output}")
    print(salida["prediction"].value_counts().to_string())


if __name__ == "__main__":
    main()
