"""Entrenamiento por consola con MLflow, con trazabilidad completa.

    python -m src.training.train

Lee:  data/raw/customer_churn_historical.csv (se baja con dvc pull)
      MLFLOW_TRACKING_URI (opcional: sin ella, los runs van a mlruns/)
      MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD (las lee MLflow solo, para DagsHub)
      MODEL_PATH (opcional: donde dejar el joblib)
Deja: models/churn_pipeline.joblib y models/model_metadata.json (modelo, umbral y linaje)
      6 runs en MLflow y la version nueva de "churn-classifier" en el Registry,
      con alias candidate (y champion si todavia no habia) y tags de linaje.
Lo usa una persona a mano; despues se sube el modelo con dvc add models + dvc push.

El umbral se elige solo con train (validacion cruzada). El test se usa para el quality
gate: recall >= 0.75 y precision mayor a la tasa de churn. Si falla, no se guarda nada.
"""

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from matplotlib.figure import Figure
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.config import CARPETA_PROYECTO, CSV_PATH, RECALL_MINIMO, get_metadata_path, get_model_path
from src.data import load_data, split_data
from src.evaluation import evaluate_model, metricas_con_umbral, print_metrics
from src.evaluation.threshold import elegir_umbral
from src.features import build_preprocessor

MLRUNS_PATH = CARPETA_PROYECTO / "mlruns"

# nombre del experimento en MLflow
EXPERIMENTO = "churn-entrega-final"

# el candidato que guardamos en joblib y en el Registry
CANDIDATO = "logreg_C1"
NOMBRE_REGISTRY = "churn-classifier"
OWNER = "Berrone-Romeo"

# margen de seguridad: en validacion cruzada el recall varia entre folds (0.72 a 0.80
# con el mismo umbral), asi que se apunta 5 puntos arriba del minimo (0.75 en test)
# para que en datos nuevos el caso malo siga cumpliendo
RECALL_OBJETIVO_TRAIN = 0.80

# los 6 runs que se comparan en MLflow (no son 6 veces lo mismo): (nombre, modelo, params)
EXPERIMENTOS = [
    # piso: siempre dice que el cliente se queda (sin preprocessing)
    ("baseline", DummyClassifier(strategy="most_frequent"), {"strategy": "most_frequent"}),
    # candidato del notebook / README
    (CANDIDATO, LogisticRegression(max_iter=1000, C=1.0, random_state=42),
     {"C": 1.0, "max_iter": 1000, "class_weight": "none"}),
    # arboles default del notebook
    ("rf_100", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
     {"n_estimators": 100, "max_depth": "none"}),
    # logreg mas regularizada
    ("logreg_C0.5", LogisticRegression(max_iter=1000, C=0.5, random_state=42),
     {"C": 0.5, "max_iter": 1000, "class_weight": "none"}),
    # logreg con peso para la clase churn (desbalance)
    ("logreg_balanced", LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=42),
     {"C": 1.0, "max_iter": 1000, "class_weight": "balanced"}),
    # RF un poco mas limitado (menos overfitting)
    ("rf_depth10", RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
     {"n_estimators": 100, "max_depth": 10}),
]

# misma validacion cruzada siempre, asi el umbral sale igual si se repite el train
CV_FOLDS = 5
RANDOM_STATE = 42


# Esta funcion sirve para saber donde guardar los runs (env MLFLOW_TRACKING_URI o la carpeta mlruns/)
def get_tracking_uri():
    """No recibe nada. Devuelve el URI como texto.

    Ejemplo: sin la variable -> "file:///.../mlruns"; con ella -> el URI de DagsHub.
    Las credenciales NO van aca: MLflow lee MLFLOW_TRACKING_USERNAME y MLFLOW_TRACKING_PASSWORD.
    """
    return os.getenv("MLFLOW_TRACKING_URI", MLRUNS_PATH.as_uri())


# Esta funcion sirve para calcular el md5 de un archivo (es el mismo hash que guarda DVC)
def calcular_md5(ruta):
    """Recibe la ruta de un archivo y devuelve su md5 en texto (32 caracteres)."""
    return hashlib.md5(Path(ruta).read_bytes()).hexdigest()


# Esta funcion sirve para saber en que commit de git se entreno el modelo
def obtener_git_commit():
    """No recibe nada. Devuelve el hash completo de HEAD.

    Si git no esta instalado o esto no es un repo, devuelve "desconocido" (no falla).
    """
    try:
        resultado = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=CARPETA_PROYECTO,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "desconocido"
    return resultado.stdout.strip()


# Esta funcion sirve para unir el preprocessing y el modelo en un solo Pipeline
def build_model_pipeline(modelo, X_train):
    """Recibe un modelo de sklearn y X_train. Devuelve un Pipeline sin entrenar: preprocessing + modelo.
    Se guarda junto, no aparte, para que train e inferencia usen exactamente lo mismo.
    """
    return Pipeline(
        steps=[
            ("preprocesar", build_preprocessor(X_train)),
            ("modelo", modelo),
        ]
    )


# Esta funcion sirve para entrenar un modelo, evaluarlo y anotarlo como Run en MLflow
def correr_run(nombre, modelo, X_train, y_train, X_test, y_test, params, linaje, usar_pipeline=True):
    """Recibe el nombre del run, el modelo, train/test y los hiperparametros.
    linaje es el dict de tags (git_commit y dataset_version) que lleva cada run.
    Entrena, mide en test (umbral 0.5) y anota params, metricas y modelo en un run de MLflow.
    El modelo se guarda con signature (columnas y tipos de entrada) e input_example (5 filas de train).
    Devuelve (modelo entrenado, run_id). Con usar_pipeline=False entrena sin preprocessing (el dummy).
    """
    entrenado = modelo
    run_id = ""

    with mlflow.start_run(run_name=nombre) as run:
        # que modelo y con que hiperparametros
        mlflow.log_param("modelo", nombre)
        for clave, valor in params.items():
            mlflow.log_param(clave, valor)
        # contexto para reproducir el run: semilla, commit y version del dataset
        mlflow.log_param("random_state", RANDOM_STATE)
        mlflow.set_tags(linaje)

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

        # guardamos el modelo adentro del run, con su contrato de entrada y un ejemplo
        ejemplo = X_train.head(5)
        firma = infer_signature(ejemplo, entrenado.predict(ejemplo))
        mlflow.sklearn.log_model(entrenado, "model", signature=firma, input_example=ejemplo)
        run_id = str(run.info.run_id)

    return entrenado, run_id


# Esta funcion sirve para elegir el umbral usando SOLO train (probabilidades out-of-fold)
def elegir_umbral_en_train(pipe_candidato, X_train, y_train):
    """Recibe el pipeline del candidato (se clona, no se toca) y el train.

    Cada fila se predice con un modelo que no la vio entrenar (validacion cruzada de 5),
    y con esas probabilidades se busca el umbral (recall >= RECALL_OBJETIVO_TRAIN).
    Devuelve el umbral como float. Si ninguno llega a ese recall, levanta ValueError.
    """
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    probas = cross_val_predict(
        clone(pipe_candidato), X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    return elegir_umbral(y_train, probas, recall_minimo=RECALL_OBJETIVO_TRAIN)


# Esta funcion sirve para frenar el train si el modelo no es lo bastante bueno en test
def verificar_gate(metricas, tasa_churn):
    """Recibe las metricas del test con el umbral y la tasa de churn del test.

    No devuelve nada si pasa. Levanta ValueError si el recall es menor al minimo
    o si la precision no supera la tasa de churn (o sea, no le gana a "todos se van").
    """
    if metricas["recall"] < RECALL_MINIMO:
        raise ValueError(
            f"Quality gate: recall {metricas['recall']:.3f} < {RECALL_MINIMO} en test"
        )
    if metricas["precision"] <= tasa_churn:
        raise ValueError(
            f"Quality gate: precision {metricas['precision']:.3f} "
            f"no supera la tasa de churn {tasa_churn:.3f} en test"
        )


# Esta funcion sirve para poner el alias candidate y, si todavia no hay, tambien champion
def asignar_alias(client, nombre, version):
    """Recibe el cliente de MLflow, el nombre del modelo y la version (texto).

    candidate siempre; champion solo si nadie lo tiene (la primera version).
    Devuelve "champion" o "candidate": el alias mas fuerte que quedo en esta version.
    """
    client.set_registered_model_alias(nombre, "candidate", version)
    try:
        client.get_model_version_by_alias(nombre, "champion")
    except MlflowException:
        client.set_registered_model_alias(nombre, "champion", version)
        return "champion"
    return "candidate"


# Esta funcion sirve para dejar en el run del candidato la matriz de confusion y el reporte con su umbral
def guardar_evidencia(run_id, y_test, proba_test, umbral):
    """Recibe el run_id del candidato, las clases reales y las probabilidades del test, y el umbral.
    No devuelve nada. Sube al run confusion_matrix.png y classification_report.json
    (precision, recall y f1 por clase), para revisar los errores sin volver a entrenar.
    """
    pred = (proba_test >= umbral).astype(int)
    clases = ["NO_CHURN", "CHURN"]
    # Figure y no pyplot: no necesita pantalla (anda igual en el CI)
    figura = Figure(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=clases, ax=figura.subplots())
    reporte = classification_report(y_test, pred, target_names=clases, output_dict=True, zero_division=0)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_figure(figura, "confusion_matrix.png")
        mlflow.log_dict(reporte, "classification_report.json")


# Esta funcion sirve para anotar en MLflow las metricas, el registro, los tags y el alias del candidato
def registrar_candidato(run_id, umbral, metricas, dataset_md5, git_commit):
    """Recibe el run_id del candidato, el umbral, sus metricas en test, el md5 del dataset y el commit.
    Lo registra en el Registry con los tags dataset_version, git_commit, threshold y owner, y le pone alias.
    Devuelve (version, alias). Las metricas *_at_threshold se suman al run del candidato;
    las de siempre (a 0.5) quedan como estaban, comparables con la entrega 1.
    """
    with mlflow.start_run(run_id=run_id):
        mlflow.log_param("threshold", umbral)
        for clave, valor in metricas.items():
            mlflow.log_metric(f"{clave}_at_threshold", valor)

    registrada = mlflow.register_model(f"runs:/{run_id}/model", NOMBRE_REGISTRY)
    version = str(registrada.version)

    client = MlflowClient()
    tags = {
        "dataset_version": dataset_md5,
        "git_commit": git_commit,
        "threshold": str(umbral),
        "owner": OWNER,
    }
    for clave, valor in tags.items():
        client.set_model_version_tag(NOMBRE_REGISTRY, version, clave, valor)
    return version, asignar_alias(client, NOMBRE_REGISTRY, version)


# Esta funcion sirve para guardar el joblib y la metadata al lado de MODEL_PATH
def guardar_artefactos(pipe_candidato, metadata):
    """Recibe el pipeline entrenado y el dict de metadata (13 claves).

    Escribe churn_pipeline.joblib y model_metadata.json (la version va solo en la metadata).
    Crea la carpeta si no existe.
    """
    model_path = get_model_path()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe_candidato, model_path)
    get_metadata_path().write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Candidato guardado:", model_path)
    print("Metadata guardada:", get_metadata_path())


# Esta funcion sirve para correr todos los modelos, elegir el candidato y guardarlo
def main():
    """No recibe nada: lee el CSV, MLFLOW_TRACKING_URI y MODEL_PATH.

    Escribe (solo si el candidato pasa el quality gate): el joblib y model_metadata.json
    en la carpeta de MODEL_PATH, y la version nueva en el Registry.
    Si el gate falla levanta ValueError y no deja nada de eso.
    """
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    print("filas, columnas:", df.shape)
    print("Train:", X_train.shape)  # type: ignore[union-attr]
    print("Test:", X_test.shape)  # type: ignore[union-attr]

    # local (mlruns/) o remoto (DagsHub), segun MLFLOW_TRACKING_URI
    mlflow.set_tracking_uri(get_tracking_uri())
    mlflow.set_experiment(EXPERIMENTO)

    # linaje que va en cada run (y despues en la version del Registry)
    dataset_md5 = calcular_md5(CSV_PATH)
    git_commit = obtener_git_commit()
    linaje = {"git_commit": git_commit, "dataset_version": dataset_md5}

    # los 6 runs de EXPERIMENTOS; del candidato se guarda el pipeline y su run_id
    for nombre, modelo, params in EXPERIMENTOS:
        # clone: cada vez que se corre main se entrena un modelo nuevo, sin estado viejo
        entrenado, run_id = correr_run(
            nombre, clone(modelo), X_train, y_train, X_test, y_test, params, linaje,
            usar_pipeline=nombre != "baseline",
        )
        if nombre == CANDIDATO:
            pipe_candidato, run_id_candidato = entrenado, run_id

    # umbral solo con train; el test queda para medir y para el quality gate
    umbral = elegir_umbral_en_train(pipe_candidato, X_train, y_train)
    proba_test = pipe_candidato.predict_proba(X_test)[:, 1]
    metricas = metricas_con_umbral(y_test, proba_test, umbral)
    print("\nUmbral:", round(umbral, 3), "| en test:", metricas)
    # la evidencia queda aunque el gate falle: sirve para ver por que fallo
    guardar_evidencia(run_id_candidato, y_test, proba_test, umbral)
    verificar_gate(metricas, y_test.mean())

    # el gate paso: recien ahora se registra y se guarda
    version, alias = registrar_candidato(
        run_id_candidato, umbral, metricas, dataset_md5, git_commit
    )
    print("Registry:", NOMBRE_REGISTRY, "version", version, "alias", alias)

    metadata = {
        "model_name": NOMBRE_REGISTRY,
        "model_version": version,
        "alias": alias,
        "run_id": run_id_candidato,
        "experiment": EXPERIMENTO,
        "git_commit": git_commit,
        "dataset_path": CSV_PATH.relative_to(CARPETA_PROYECTO).as_posix(),
        "dataset_md5": dataset_md5,
        "threshold": umbral,
        "recall_at_threshold": metricas["recall"],
        "precision_at_threshold": metricas["precision"],
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "owner": OWNER,
    }
    guardar_artefactos(pipe_candidato, metadata)
    print("Runs en MLflow:", get_tracking_uri())


if __name__ == "__main__":
    main()
