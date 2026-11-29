"""Metricas con umbral propio (src/evaluation/metrics.py)."""

from src.evaluation.metrics import metricas_con_umbral


# Esta funcion sirve para comprobar precision y recall con un umbral que no es 0.5
def test_metricas_con_umbral_bajo_sube_el_recall():
    y_true = [1, 1, 0, 0]
    y_score = [0.4, 0.9, 0.35, 0.1]

    # con 0.5 solo acierta un churn; con 0.3 los dos, pero suma un falso positivo
    m = metricas_con_umbral(y_true, y_score, 0.5)
    assert m["recall"] == 0.5
    assert m["precision"] == 1.0

    m = metricas_con_umbral(y_true, y_score, 0.3)
    assert m["recall"] == 1.0
    assert abs(m["precision"] - 2 / 3) < 1e-9


# Esta funcion sirve para comprobar que el umbral es inclusivo (proba == umbral cuenta como churn)
def test_metricas_con_umbral_es_inclusivo():
    m = metricas_con_umbral([1, 0], [0.5, 0.2], 0.5)
    assert m["recall"] == 1.0


# Esta funcion sirve para comprobar que sin ningun churn predicho la precision queda en 0
def test_metricas_con_umbral_sin_predicciones_positivas():
    m = metricas_con_umbral([1, 0], [0.4, 0.2], 0.9)
    assert m["precision"] == 0.0
    assert m["recall"] == 0.0
