"""Columnas y rutas compartidas (src/config.py)."""

import pytest

from src.config import (
    CATEGORICAS,
    FEATURE_COLUMNS,
    NUMERICAS,
    get_metadata_path,
    get_model_path,
)


# Esta funcion sirve para comprobar que las columnas numericas y categoricas son todas las features
def test_feature_columns_son_numericas_mas_categoricas():
    assert len(FEATURE_COLUMNS) == 19
    assert set(FEATURE_COLUMNS) == set(NUMERICAS) | set(CATEGORICAS)
    assert len(NUMERICAS) + len(CATEGORICAS) == len(FEATURE_COLUMNS)


# Esta funcion sirve para comprobar la ruta por defecto del modelo
def test_model_path_por_defecto(monkeypatch):
    monkeypatch.delenv("MODEL_PATH", raising=False)
    ruta = get_model_path()
    assert ruta.name == "churn_pipeline.joblib"
    assert ruta.parent.name == "models"


# Esta funcion sirve para comprobar que MODEL_PATH por env cambia la ruta (y la de metadata)
def test_model_path_por_env(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "otro.joblib"))
    assert get_model_path() == tmp_path / "otro.joblib"
    assert get_metadata_path() == tmp_path / "model_metadata.json"


# Esta funcion sirve para comprobar que con una ruta inexistente get_model falla claro
def test_model_path_inexistente_da_file_not_found(monkeypatch, tmp_path):
    from src.inference import predict

    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "no_existe.joblib"))
    monkeypatch.setattr(predict, "_modelo", None)
    with pytest.raises(FileNotFoundError):
        predict.get_model()


# Esta funcion sirve para comprobar que los campos del schema de la API son las FEATURE_COLUMNS
def test_schema_tiene_las_mismas_columnas_que_config():
    from app.schemas import CustomerFeatures

    assert list(CustomerFeatures.model_fields) == FEATURE_COLUMNS


# Esta funcion sirve para comprobar que sin APP_VERSION la version de la app es "dev" (build local)
def test_app_version_por_defecto(monkeypatch):
    from src.config import get_app_version

    monkeypatch.delenv("APP_VERSION", raising=False)
    assert get_app_version() == "dev"


# Esta funcion sirve para comprobar que la version de la app sale de APP_VERSION (la pone el release en la imagen)
def test_app_version_por_env(monkeypatch):
    from src.config import get_app_version

    monkeypatch.setenv("APP_VERSION", "1.0.2")
    assert get_app_version() == "1.0.2"
