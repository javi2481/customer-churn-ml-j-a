"""Generador de trafico para ver la API en Grafana (Clase 15).

Manda clientes reales de un CSV a /predict y, cada tanto, un request invalido
(para que aparezcan errores 422 en el dashboard).

    python -m scripts.generate_traffic                            # 200 clientes del historico
    python -m scripts.generate_traffic --source production        # clientes de produccion (con drift)
    python -m scripts.generate_traffic --n 500 --invalid 0.3      # mas errores

Se corre con .venv (el de la API), con la API levantada en Docker.
"""

import argparse
import random
import time
from collections import Counter
from pathlib import Path

import httpx
import pandas as pd

from src.config import FEATURE_COLUMNS

# scripts/ -> raiz del repo
CARPETA_PROYECTO = Path(__file__).resolve().parent.parent
FUENTES = {
    "historical": CARPETA_PROYECTO / "data" / "raw" / "customer_churn_historical.csv",
    "production": CARPETA_PROYECTO / "data" / "production" / "customer_churn_current.csv",
}


# Esta funcion sirve para convertir una fila del CSV en el JSON que espera /predict
def fila_a_payload(fila):
    """Recibe una fila del CSV (Series de pandas). Devuelve el dict con las 19 features para mandar a /predict.
    Pasa los numeros a int/float de Python y TotalCharges vacio a None (null en el JSON).
    """
    payload = {col: fila[col] for col in FEATURE_COLUMNS}
    payload["SeniorCitizen"] = int(payload["SeniorCitizen"])
    payload["tenure"] = int(payload["tenure"])
    payload["MonthlyCharges"] = float(payload["MonthlyCharges"])
    # TotalCharges puede venir vacio: se manda null y el pipeline lo imputa
    total = pd.to_numeric(payload["TotalCharges"], errors="coerce")
    payload["TotalCharges"] = None if pd.isna(total) else float(total)
    return payload


# Esta funcion sirve para romper un payload a proposito (la API tiene que devolver 422)
def romper_payload(payload):
    """Recibe un payload valido. Devuelve una copia con un error al azar
    (tenure fuera de rango, un Contract que no existe o sin MonthlyCharges). El original no se toca.
    """
    roto = dict(payload)
    tipo = random.choice(["fuera_de_rango", "categoria_nueva", "falta_campo"])
    if tipo == "fuera_de_rango":
        roto["tenure"] = 999
    elif tipo == "categoria_nueva":
        roto["Contract"] = "Weekly"
    else:
        del roto["MonthlyCharges"]
    return roto


# Esta funcion sirve para mandar los requests y contar como respondio la API
def main():
    """Lee los argumentos de consola, manda --n requests a /predict y al final imprime
    cuantos salieron por status y que % fue CHURN. Si la API no responde, cuenta "sin_respuesta" y sigue.
    """
    parser = argparse.ArgumentParser(description="Genera trafico contra la API de churn")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--source", choices=FUENTES.keys(), default="historical")
    parser.add_argument("--n", type=int, default=200, help="cantidad de requests")
    parser.add_argument("--invalid", type=float, default=0.1, help="proporcion de requests invalidos")
    parser.add_argument("--pause", type=float, default=0.05, help="segundos entre requests")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    df = pd.read_csv(FUENTES[args.source])
    filas = df.sample(n=args.n, replace=args.n > len(df), random_state=args.seed)

    statuses = Counter()
    predicciones = Counter()
    print(f"Mandando {args.n} requests de '{args.source}' a {args.url} ...")
    with httpx.Client(base_url=args.url, timeout=10) as client:
        for _, fila in filas.iterrows():
            payload = fila_a_payload(fila)
            if random.random() < args.invalid:
                payload = romper_payload(payload)
            try:
                r = client.post("/predict", json=payload)
            except httpx.HTTPError as exc:
                statuses["sin_respuesta"] += 1
                print(f"  error de conexion: {exc}")
                continue
            statuses[r.status_code] += 1
            if r.status_code == 200:
                predicciones[r.json()["prediction"]] += 1
            time.sleep(args.pause)

    print(f"Status: {dict(statuses)}")
    print(f"Predicciones: {dict(predicciones)}")
    total_ok = sum(predicciones.values())
    if total_ok:
        print(f"% CHURN: {predicciones['CHURN'] / total_ok:.1%}")


if __name__ == "__main__":
    main()
