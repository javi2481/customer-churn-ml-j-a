"""La API carga el modelo al arrancar con lifespan (no con on_event)."""

import importlib
import warnings

import pytest
from fastapi.testclient import TestClient

from src.inference import predict


# Esta funcion sirve para comprobar que arrancar la API carga el modelo sin DeprecationWarning
def test_arranque_carga_modelo_sin_deprecation(monkeypatch):
    import app.main

    monkeypatch.setattr(predict, "_modelo", None)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        # se recarga el modulo porque el warning de on_event sale al definir la app
        recargado = importlib.reload(app.main)
        with TestClient(recargado.app):
            assert predict._modelo is not None


# Esta funcion sirve para comprobar que sin modelo la API no arranca
def test_arranque_sin_modelo_falla(monkeypatch, tmp_path):
    from app.main import app

    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "no_existe.joblib"))
    monkeypatch.setattr(predict, "_modelo", None)
    with pytest.raises(FileNotFoundError):
        with TestClient(app):
            pass
