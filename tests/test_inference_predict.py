"""Contrato de inferencia de predict_churn (sin pasar por la API)."""

import json

import pytest

from src.config import get_metadata_path
from src.inference import predict
from src.inference.predict import get_metadata, get_threshold, predict_churn, risk_from_probability


# Esta funcion sirve para comprobar que la prediccion trae los 4 campos con tipos y valores correctos
def test_predict_contract(sample_customer):
    # predict_churn: corre el pipeline y arma prediction / probability / risk_level / model_version
    result = predict_churn(sample_customer)

    assert set(result.keys()) == {"prediction", "probability", "risk_level", "model_version"}
    assert result["prediction"] in ["CHURN", "NO_CHURN"]
    assert isinstance(result["probability"], float)
    assert 0.0 <= result["probability"] <= 1.0
    assert result["risk_level"] in ["LOW", "MEDIUM", "HIGH"]
    # la version sale de model_metadata.json, no de otro archivo
    assert result["model_version"] == json.loads(get_metadata_path().read_text(encoding="utf-8"))["model_version"]


# Esta funcion sirve para comprobar que el risk_level corresponde a la probabilidad
def test_risk_level_matches_probability(sample_customer):
    result = predict_churn(sample_customer)
    # risk_from_probability: pasa la probabilidad a LOW / MEDIUM / HIGH
    assert result["risk_level"] == risk_from_probability(result["probability"], get_threshold())


# Esta funcion sirve para comprobar que LOW corta en el umbral del modelo y HIGH en 0.70
# parametrize: corre este test una vez por cada caso (probability, umbral, esperado)
@pytest.mark.parametrize(
    "probability, umbral, esperado",
    [
        (0.0, 0.226, "LOW"),
        (0.22, 0.226, "LOW"),
        (0.226, 0.226, "MEDIUM"),
        (0.25, 0.226, "MEDIUM"),
        (0.69, 0.226, "MEDIUM"),
        (0.70, 0.226, "HIGH"),
        (1.0, 0.226, "HIGH"),
        (0.45, 0.5, "LOW"),
        (0.5, 0.5, "MEDIUM"),
    ],
)
def test_risk_thresholds(probability, umbral, esperado):
    assert risk_from_probability(probability, umbral) == esperado


# Esta funcion sirve para comprobar que un cliente CHURN nunca sale con riesgo LOW
@pytest.mark.parametrize("probability", [0.226, 0.25, 0.29, 0.5, 0.9])
def test_churn_nunca_es_riesgo_low(probability):
    umbral = 0.226
    assert probability >= umbral
    assert risk_from_probability(probability, umbral) != "LOW"


# Esta funcion sirve para comprobar que si falta una feature tira ValueError
def test_missing_feature_raises_error(sample_customer):
    del sample_customer["tenure"]
    # pytest.raises: el test pasa solo si adentro se tira ValueError
    with pytest.raises(ValueError):
        predict_churn(sample_customer)


# Esta funcion sirve para comprobar que con umbral 0.3 una probabilidad de 0.4 es CHURN (con 0.5 no)
@pytest.mark.parametrize(
    "umbral, proba, esperado",
    [(0.3, 0.4, "CHURN"), (0.5, 0.4, "NO_CHURN"), (0.4, 0.4, "CHURN"), (0.226, 0.2, "NO_CHURN")],
)
def test_prediccion_usa_el_umbral_de_la_metadata(usar_modelo_falso, sample_customer, umbral, proba, esperado):
    usar_modelo_falso(proba, {"model_version": "7", "threshold": umbral})
    result = predict_churn(sample_customer)
    assert result["prediction"] == esperado
    assert result["model_version"] == "7"
    # el risk_level usa el mismo umbral (LOW abajo del umbral, HIGH desde 0.70)
    assert result["risk_level"] == risk_from_probability(proba, get_threshold())


# Esta funcion sirve para comprobar que si la metadata no trae umbral se usa 0.5
def test_sin_umbral_en_la_metadata_usa_0_5(usar_modelo_falso, sample_customer):
    usar_modelo_falso(0.4, {"model_version": "7"})
    assert get_threshold() == 0.5
    assert predict_churn(sample_customer)["prediction"] == "NO_CHURN"
    usar_modelo_falso(0.6, {"model_version": "7"})
    assert predict_churn(sample_customer)["prediction"] == "CHURN"


# Esta funcion sirve para comprobar que get_metadata lee el JSON de models/ y que falta -> FileNotFoundError
def test_get_metadata_lee_el_json_y_falla_si_no_esta(monkeypatch, tmp_path):
    monkeypatch.setattr(predict, "_metadata", None)
    assert get_metadata()["model_name"] == "churn-classifier"
    assert get_metadata()["threshold"] == get_threshold()

    monkeypatch.setattr(predict, "_metadata", None)
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "churn_pipeline.joblib"))
    with pytest.raises(FileNotFoundError, match="model_metadata.json"):
        get_metadata()
