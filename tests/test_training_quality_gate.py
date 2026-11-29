"""Quality gate sobre el modelo guardado en models/ (el que se va a publicar).

Usa el joblib y model_metadata.json que deja train.py (se bajan con dvc pull).
Si todavia no existe model_metadata.json (modelo de antes de la trazabilidad),
se saltea: se activa solo despues de reentrenar.
"""

import json

import joblib
import pytest

from src.config import RECALL_MINIMO, get_metadata_path, get_model_path
from src.data import load_data, split_data
from src.evaluation import metricas_con_umbral


# Esta funcion sirve para cargar modelo, umbral y el test de siempre (mismo split fijo del train)
@pytest.fixture(scope="module")
def modelo_y_test():
    if not get_metadata_path().exists():
        pytest.skip("falta models/model_metadata.json: reentrenar (python -m src.training.train)")
    modelo = joblib.load(get_model_path())
    umbral = json.loads(get_metadata_path().read_text(encoding="utf-8"))["threshold"]
    _, X_test, _, y_test = split_data(load_data())
    return modelo, umbral, X_test, y_test


# Esta funcion sirve para comprobar que el modelo guardado detecta al menos el 75% de los churn
def test_el_modelo_guardado_cumple_el_recall_minimo(modelo_y_test):
    modelo, umbral, X_test, y_test = modelo_y_test
    proba = modelo.predict_proba(X_test)[:, 1]
    assert metricas_con_umbral(y_test, proba, umbral)["recall"] >= RECALL_MINIMO


# Esta funcion sirve para comprobar que el modelo guardado le gana a decir "todos se van"
def test_el_modelo_guardado_supera_la_tasa_de_churn(modelo_y_test):
    modelo, umbral, X_test, y_test = modelo_y_test
    proba = modelo.predict_proba(X_test)[:, 1]
    assert metricas_con_umbral(y_test, proba, umbral)["precision"] > y_test.mean()


# Esta funcion sirve para comprobar que el umbral de la metadata es el que midio train.py
def test_la_metadata_coincide_con_lo_medido_en_test(modelo_y_test):
    modelo, umbral, X_test, y_test = modelo_y_test
    meta = json.loads(get_metadata_path().read_text(encoding="utf-8"))
    proba = modelo.predict_proba(X_test)[:, 1]
    m = metricas_con_umbral(y_test, proba, umbral)
    assert abs(m["recall"] - meta["recall_at_threshold"]) < 1e-9
    assert abs(m["precision"] - meta["precision_at_threshold"]) < 1e-9
