"""Tests del scoring por lote (scripts/score_batch.py) sobre data/scoring/scoring_batch.csv."""

import pandas as pd
import pytest

from scripts.score_batch import SCORING_CSV, main, puntuar_lote
from src.data import load_data
from src.inference.predict import predict_churn


# Esta funcion sirve para darle a los tests el lote de produccion (necesita dvc pull antes)
@pytest.fixture
def lote():
    return load_data(SCORING_CSV)


# Esta funcion sirve para comprobar que el lote completo de produccion se puntua sin errores
def test_lote_completo_se_acepta(lote):
    salida = puntuar_lote(lote)

    assert len(salida) == len(lote) == 100
    assert list(salida.columns) == ["customerID", "prediction", "probability", "risk_level", "model_version"]
    assert salida["customerID"].tolist() == lote["customerID"].tolist()
    assert salida["prediction"].isin(["CHURN", "NO_CHURN"]).all()
    assert salida["risk_level"].isin(["LOW", "MEDIUM", "HIGH"]).all()


# Esta funcion sirve para comprobar que cada fila da lo mismo que predecir ese cliente solo
def test_cada_fila_igual_a_predict_churn(lote):
    salida = puntuar_lote(lote)

    for i in [0, 1, 50, 99]:
        fila = lote.iloc[i].drop("customerID").to_dict()
        esperado = predict_churn(fila)
        assert salida.iloc[i]["prediction"] == esperado["prediction"]
        assert salida.iloc[i]["probability"] == pytest.approx(esperado["probability"])
        assert salida.iloc[i]["risk_level"] == esperado["risk_level"]


# Esta funcion sirve para comprobar que si falta una columna se corta con error y no se escribe nada
def test_columna_faltante_no_escribe_salida(tmp_path):
    entrada = tmp_path / "lote.csv"
    salida = tmp_path / "predicciones.csv"
    load_data(SCORING_CSV).drop(columns=["tenure"]).to_csv(entrada, index=False)

    with pytest.raises(ValueError, match="tenure"):
        main(["--input", str(entrada), "--output", str(salida)])
    assert not salida.exists()


# Esta funcion sirve para comprobar que main escribe el CSV de salida con una fila por cliente
def test_main_escribe_el_csv(tmp_path):
    salida = tmp_path / "predicciones.csv"
    main(["--output", str(salida)])

    df = pd.read_csv(salida)
    assert len(df) == 100
    assert "customerID" in df.columns
