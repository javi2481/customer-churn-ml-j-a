"""Tests de elegir_umbral (src/evaluation/threshold.py).

Usa datos chicos armados a mano, sin modelo ni archivos.
    python -m pytest tests/test_evaluation_threshold.py
"""

import pytest

from src.evaluation.threshold import elegir_umbral


# Esta funcion sirve para comprobar que elige el umbral con mas precision entre los que llegan al recall minimo
def test_elige_el_umbral_de_mayor_precision_con_recall_minimo():
    y_true = [1, 1, 1, 1, 0, 0, 0, 0]
    probas = [0.9, 0.8, 0.7, 0.4, 0.6, 0.3, 0.2, 0.1]
    # con 0.7: recall 3/4 = 0.75 y precision 1.0. Con 0.4: recall 1.0 pero precision 4/5
    assert elegir_umbral(y_true, probas, recall_minimo=0.75) == 0.7


# Esta funcion sirve para comprobar que si se pide mas recall, el umbral baja
def test_con_mas_recall_pedido_el_umbral_baja():
    y_true = [1, 1, 1, 1, 0, 0, 0, 0]
    probas = [0.9, 0.8, 0.7, 0.4, 0.6, 0.3, 0.2, 0.1]
    # recall 1.0 solo se logra de 0.4 para abajo, y ahi 0.4 es el de mayor precision
    assert elegir_umbral(y_true, probas, recall_minimo=1.0) == 0.4


# Esta funcion sirve para comprobar que en un empate de precision gana el umbral mas alto
def test_empate_de_precision_gana_el_umbral_mas_alto():
    y_true = [1, 1, 0, 0]
    probas = [0.9, 0.8, 0.2, 0.1]
    # con recall_minimo=0.5 sirven 0.9 y 0.8: los dos tienen precision 1.0
    assert elegir_umbral(y_true, probas, recall_minimo=0.5) == 0.9


# Esta funcion sirve para comprobar el error cuando no hay clientes que se van
def test_sin_positivos_da_value_error():
    with pytest.raises(ValueError, match="positivos"):
        elegir_umbral([0, 0, 0], [0.1, 0.5, 0.9])


# Esta funcion sirve para comprobar el error cuando ningun umbral llega al recall pedido
def test_sin_candidatos_da_value_error():
    y_true = [1, 0]
    probas = [0.5, 0.4]
    # un recall mayor a 1 no lo logra ningun umbral
    with pytest.raises(ValueError, match="recall"):
        elegir_umbral(y_true, probas, recall_minimo=1.5)
