"""Que el schema de la API acepte los valores reales de los datos.

Lee:  data/raw/customer_churn_historical.csv y data/scoring/scoring_batch.csv (dvc pull)
Compara cada valor contra los Literal de app/schemas.py.
    python -m pytest tests/test_api_schema_consistency.py
"""

from typing import get_args

import pandas as pd
import pytest

from app.schemas import CustomerFeatures
from src.config import CATEGORICAS, FEATURE_COLUMNS

HISTORICO = "data/raw/customer_churn_historical.csv"
SCORING = "data/scoring/scoring_batch.csv"


# Esta funcion sirve para leer un CSV como lo hace el proyecto (TotalCharges vacio queda en NaN)
def leer(ruta):
    df = pd.read_csv(ruta)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


# Esta funcion sirve para armar el payload de una fila (TotalCharges vacio va como None, igual que en /predict)
def a_payload(fila):
    payload = {col: fila[col] for col in FEATURE_COLUMNS}
    if pd.isna(payload["TotalCharges"]):
        payload["TotalCharges"] = None
    return payload


# Esta funcion sirve para comprobar que cada categoria del historico esta en su Literal
@pytest.mark.parametrize("columna", [c for c in CATEGORICAS if c != "SeniorCitizen"])
def test_categorias_del_historico_estan_en_el_schema(columna):
    permitidos = set(get_args(CustomerFeatures.model_fields[columna].annotation))
    vistos = set(leer(HISTORICO)[columna].unique())
    assert vistos <= permitidos


# Esta funcion sirve para comprobar que cada fila del lote de produccion pasa la validacion
def test_todas_las_filas_de_scoring_batch_son_aceptadas():
    df = leer(SCORING)
    assert len(df) > 0
    for _, fila in df.iterrows():
        CustomerFeatures(**a_payload(fila))


# Esta funcion sirve para comprobar que las filas del historico con TotalCharges vacio se aceptan
# (scoring_batch no trae ninguna, por eso se usa el historico)
def test_historico_con_total_charges_vacio_se_acepta():
    df = leer(HISTORICO)
    vacios = df[df["TotalCharges"].isna()]
    assert len(vacios) > 0
    for _, fila in vacios.iterrows():
        assert CustomerFeatures(**a_payload(fila)).TotalCharges is None


# Esta funcion sirve para comprobar que un valor fuera de categoria si se rechaza (el test no es trivial)
def test_categoria_desconocida_se_rechaza():
    df = leer(SCORING)
    payload = a_payload(df.iloc[0])
    payload["Contract"] = "Three year"
    with pytest.raises(ValueError):
        CustomerFeatures(**payload)
