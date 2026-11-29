"""prediction_drift cuenta CHURN con el umbral de la metadata, no con el 0.5 del modelo."""

import numpy as np
import pytest

from monitoring.prediction_drift import resumir_predicciones


# Esta clase sirve para tener un modelo falso que devuelve una lista fija de probabilidades
class ModeloConProbas:
    def __init__(self, probas):
        self.probas = np.array(probas)

    def predict_proba(self, X):
        return np.column_stack([1 - self.probas, self.probas])


# Esta funcion sirve para comprobar el % de CHURN, la probabilidad media y el riesgo con distintos umbrales
@pytest.mark.parametrize("umbral, pct_churn_esperado", [(0.6, 0.25), (0.5, 0.5), (0.3, 0.75), (0.1, 1.0)])
def test_resumir_predicciones_usa_el_umbral(tmp_path, df_raw, umbral, pct_churn_esperado):
    csv = tmp_path / "lote.csv"
    df_raw.head(4).to_csv(csv, index=False)
    modelo = ModeloConProbas([0.1, 0.35, 0.5, 0.8])

    resumen = resumir_predicciones(csv, modelo, umbral)

    assert resumen["filas"] == 4
    assert resumen["pct_churn"] == pct_churn_esperado
    assert resumen["prob_media"] == pytest.approx(0.4375)
    # LOW es lo que no llega al umbral (NO_CHURN); HIGH arranca en 0.70 (solo la proba 0.8)
    assert resumen["LOW"] == pytest.approx(1 - pct_churn_esperado)
    assert resumen["HIGH"] == pytest.approx(0.25)
    assert resumen["MEDIUM"] == pytest.approx(pct_churn_esperado - 0.25)
