"""Entrenamiento por consola con MLflow.

    python -m src.training.train

Corre varios modelos, guarda cada uno como un Run en MLflow,
registra el candidato en el Model Registry y deja un joblib en models/.
"""

from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import get_model_path
from src.data import load_data, split_data
from src.evaluation import evaluate_model, print_metrics
from src.features import build_preprocessor

# src/training/ -> raiz del repo
CARPETA_PROYECTO = Path(__file__).resolve().parent.parent.parent
VERSION_PATH = CARPETA_PROYECTO / "models" / "model_version.txt"
MLRUNS_PATH = CARPETA_PROYECTO / "mlruns"

# nombre del experimento en MLflow
EXPERIMENTO = "churn-entrega-1"

# el candidato que guardamos en joblib y en el Registry
CANDIDATO = "logreg_C1"
NOMBRE_REGISTRY = "churn-classifier"


# Esta funcion sirve para unir el preprocessing y el modelo en un solo Pipeline
def build_model_pipeline(modelo, X_train):
    """Se guarda junto, no aparte, para que train e inferencia usen lo mismo."""
    return Pipeline(
        steps=[
            ("preprocesar", build_preprocessor(X_train)),
            ("modelo", modelo),
        ]
    )


# Esta funcion sirve para entrenar un modelo, evaluarlo y anotarlo como Run en MLflow
def correr_run(nombre, modelo, X_train, y_train, X_test, y_test, params, usar_pipeline=True):
    """Devuelve (modelo, run_id)."""
    entrenado = modelo
    run_id = ""

    with mlflow.start_run(run_name=nombre) as run:
        # que modelo y con que hiperparametros
        mlflow.log_param("modelo", nombre)
        for clave, valor in params.items():
            mlflow.log_param(clave, valor)

        if usar_pipeline:
            pipe = build_model_pipeline(modelo, X_train)
            pipe.fit(X_train, y_train)
            entrenado = pipe
        else:
            # el dummy no necesita preprocessing
            modelo.fit(X_train, y_train)
            entrenado = modelo

        metrics = evaluate_model(entrenado, X_test, y_test)
        print_metrics(nombre.upper(), metrics)

        for clave, valor in metrics.items():
            mlflow.log_metric(clave, valor)

        # guardamos el modelo adentro del run
        mlflow.sklearn.log_model(entrenado, "model")
        run_id = str(run.info.run_id)

    return entrenado, run_id


# Esta funcion sirve para correr todos los modelos, elegir el candidato y guardarlo
def main():
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    print("filas, columnas:", df.shape)
    print("Train:", X_train.shape)  # type: ignore[union-attr]
    print("Test:", X_test.shape)  # type: ignore[union-attr]

    # los runs se guardan en la carpeta mlruns/ del proyecto
    mlflow.set_tracking_uri(MLRUNS_PATH.as_uri())
    mlflow.set_experiment(EXPERIMENTO)

    # --- 6 runs razonados (no son 6 veces lo mismo) ---

    # 1) piso: siempre dice que el cliente se queda
    correr_run(
        "baseline",
        DummyClassifier(strategy="most_frequent"),
        X_train,
        y_train,
        X_test,
        y_test,
        params={"strategy": "most_frequent"},
        usar_pipeline=False,
    )

    # 2) candidato del notebook / README
    pipe_candidato, run_id_candidato = correr_run(
        CANDIDATO,
        LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        X_train,
        y_train,
        X_test,
        y_test,
        params={"C": 1.0, "max_iter": 1000, "class_weight": "none"},
    )

    # 3) arboles default del notebook
    correr_run(
        "rf_100",
        RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        X_train,
        y_train,
        X_test,
        y_test,
        params={"n_estimators": 100, "max_depth": "none"},
    )

    # 4) logreg mas regularizada
    correr_run(
        "logreg_C0.5",
        LogisticRegression(max_iter=1000, C=0.5, random_state=42),
        X_train,
        y_train,
        X_test,
        y_test,
        params={"C": 0.5, "max_iter": 1000, "class_weight": "none"},
    )

    # 5) logreg con peso para la clase churn (desbalance)
    correr_run(
        "logreg_balanced",
        LogisticRegression(
            max_iter=1000, C=1.0, class_weight="balanced", random_state=42
        ),
        X_train,
        y_train,
        X_test,
        y_test,
        params={"C": 1.0, "max_iter": 1000, "class_weight": "balanced"},
    )

    # 6) RF un poco mas limitado (menos overfitting)
    correr_run(
        "rf_depth10",
        RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
        ),
        X_train,
        y_train,
        X_test,
        y_test,
        params={"n_estimators": 100, "max_depth": 10},
    )

    # Model Registry: este modelo sale de ESTE run (lineage)
    model_uri = f"runs:/{run_id_candidato}/model"
    registrada = mlflow.register_model(model_uri, NOMBRE_REGISTRY)
    print("\nRegistry:", NOMBRE_REGISTRY)
    print("Version:", registrada.version)
    print("Run de origen:", run_id_candidato)

    # joblib del candidato (mismo que el run logreg_C1)
    model_path = get_model_path()
    model_path.parent.mkdir(exist_ok=True)
    joblib.dump(pipe_candidato, model_path)
    print("Candidato guardado:", model_path)

    # la version del Registry va al lado del joblib, asi la API informa la real
    VERSION_PATH.write_text(str(registrada.version), encoding="utf-8")
    print("Version guardada:", VERSION_PATH)
    print("Runs en MLflow. Para verlos: mlflow ui --backend-store-uri", MLRUNS_PATH)


if __name__ == "__main__":
    main()
