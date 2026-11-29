"""El joblib existe, carga y expone predict / predict_proba."""

from src.config import get_model_path
from src.inference.predict import get_model


# Esta funcion sirve para comprobar que el joblib del modelo existe en models/
def test_model_file_exists():
    # get_model_path: ruta a models/churn_pipeline.joblib (se genera con python -m src.training.train)
    assert get_model_path().exists()


# Esta funcion sirve para comprobar que el modelo carga y puede predecir
def test_model_loads():
    # get_model: lee el joblib y lo deja en memoria
    modelo = get_model()
    assert hasattr(modelo, "predict")
    assert hasattr(modelo, "predict_proba")
