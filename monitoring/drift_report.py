"""Reporte de Data Drift con Evidently (Clase 15, consigna Entrega Final).

Compara los datos con los que se entreno el modelo (referencia)
contra el lote que simula produccion (actual).

    .venv-monitoring\\Scripts\\python -m monitoring.drift_report

Genera:
    reports/drift_report.html  — el reporte para abrir en el navegador
    reports/drift_summary.json — el resumen por columna (para el analisis)

Se corre desde la raiz del repo con .venv-monitoring, no con .venv (ver requirements-monitoring.txt).
"""

from pathlib import Path

import json

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset, DataQualityPreset
from evidently.report import Report

from src.config import CATEGORICAS, NUMERICAS

# monitoring/ -> raiz del repo
CARPETA_PROYECTO = Path(__file__).resolve().parent.parent
REFERENCE_PATH = CARPETA_PROYECTO / "data" / "raw" / "customer_churn_historical.csv"
CURRENT_PATH = CARPETA_PROYECTO / "data" / "production" / "customer_churn_current.csv"
REPORTS_DIR = CARPETA_PROYECTO / "reports"

# las mismas features que usa el modelo (sin customerID ni Churn)
# SeniorCitizen es 0/1: si no se aclara, Evidently la trata como numero
NUMERICAS_DRIFT = [c for c in NUMERICAS if c != "SeniorCitizen"]
CATEGORICAS_DRIFT = ["SeniorCitizen"] + CATEGORICAS


# Esta funcion sirve para leer un CSV y quedarse solo con las features del modelo
def cargar_features(path):
    """Recibe la ruta de un CSV. Devuelve un DataFrame solo con las features del modelo.
    TotalCharges vacio queda como NaN. Si el archivo no esta levanta FileNotFoundError (falta dvc pull).
    """
    if not path.exists():
        raise FileNotFoundError(f"No esta {path}. Corre primero: dvc pull")
    df = pd.read_csv(path)
    # TotalCharges puede venir vacio (clientes nuevos)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df[NUMERICAS_DRIFT + CATEGORICAS_DRIFT]


# Esta funcion sirve para sacar del reporte de Evidently que columnas tienen drift
def resumen_drift(report):
    """Recibe el reporte de Evidently ya corrido. Devuelve un dict con cuantas columnas tienen drift
    y una lista por columna (tipo, test, score, drift), primero las que tienen drift.
    Ejemplo: resumen_drift(report)["columnas_con_drift"] -> 11
    """
    resultado = report.as_dict()
    for metrica in resultado["metrics"]:
        if metrica["metric"] == "DataDriftTable":
            tabla = metrica["result"]
            break

    columnas = []
    for nombre, datos in tabla["drift_by_columns"].items():
        columnas.append({
            "columna": nombre,
            "tipo": datos["column_type"],
            "test": datos["stattest_name"],
            "score": round(datos["drift_score"], 4),
            "drift": datos["drift_detected"],
        })
    # primero las que tienen drift, despues por score
    columnas.sort(key=lambda c: (not c["drift"], -c["score"]))

    return {
        "columnas_analizadas": tabla["number_of_columns"],
        "columnas_con_drift": tabla["number_of_drifted_columns"],
        "proporcion_con_drift": round(tabla["share_of_drifted_columns"], 4),
        "dataset_drift": tabla["dataset_drift"],
        "columnas": columnas,
    }


# Esta funcion sirve para generar el reporte de drift y guardarlo en reports/
def main():
    """No recibe nada: lee el historico (referencia) y el lote de produccion (actual).
    Deja reports/drift_report.html y reports/drift_summary.json e imprime el resumen por consola.
    Si falta algun CSV levanta FileNotFoundError.
    """
    reference = cargar_features(REFERENCE_PATH)
    current = cargar_features(CURRENT_PATH)
    print(f"Referencia: {len(reference)} filas | Actual: {len(current)} filas")

    column_mapping = ColumnMapping(
        numerical_features=NUMERICAS_DRIFT,
        categorical_features=CATEGORICAS_DRIFT,
    )
    report = Report(metrics=[DataQualityPreset(), DataDriftPreset()])
    report.run(
        reference_data=reference,
        current_data=current,
        column_mapping=column_mapping,
    )

    REPORTS_DIR.mkdir(exist_ok=True)
    html_path = REPORTS_DIR / "drift_report.html"
    report.save_html(str(html_path))

    resumen = resumen_drift(report)
    json_path = REPORTS_DIR / "drift_summary.json"
    json_path.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Columnas con drift: {resumen['columnas_con_drift']} de "
        f"{resumen['columnas_analizadas']} | dataset_drift={resumen['dataset_drift']}"
    )
    for c in resumen["columnas"]:
        marca = "DRIFT" if c["drift"] else "  ok "
        print(f"  [{marca}] {c['columna']:<18} {c['test']:<28} score={c['score']}")
    print(f"Reporte: {html_path}")


if __name__ == "__main__":
    main()
