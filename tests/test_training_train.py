"""Entrenamiento con trazabilidad (src/training/train.py).

Todo corre con un MLflow en carpeta temporal y MODEL_PATH temporal:
no usa red, no usa DagsHub y no toca models/ ni mlruns/.
"""

import json
import re
import subprocess

import pytest
from mlflow import MlflowClient

from src.config import CARPETA_PROYECTO
from src.data import load_data
from src.training import train

DVC_CSV = CARPETA_PROYECTO / "data" / "raw" / "customer_churn_historical.csv.dvc"

CLAVES_METADATA = {
    "model_name", "model_version", "alias", "run_id", "experiment", "git_commit",
    "dataset_path", "dataset_md5", "threshold", "recall_at_threshold",
    "precision_at_threshold", "trained_at", "owner",
}


# Esta funcion sirve para leer el md5 que DVC guardo en el .dvc del CSV
def md5_del_dvc():
    texto = DVC_CSV.read_text(encoding="utf-8")
    return re.search(r"md5: ([0-9a-f]{32})\s", texto).group(1)


# Esta funcion sirve para entrenar UNA vez (con carpetas temporales) y reusar el resultado
@pytest.fixture(scope="module")
def entrenado(tmp_path_factory):
    carpeta = tmp_path_factory.mktemp("entrenamiento")
    mp = pytest.MonkeyPatch()
    mp.setenv("MLFLOW_TRACKING_URI", (carpeta / "mlruns").as_uri())
    mp.setenv("MODEL_PATH", str(carpeta / "models" / "churn_pipeline.joblib"))
    # finally: si el train falla, las variables vuelven igual (no ensucian los tests que siguen)
    try:
        train.main()
    finally:
        mp.undo()

    metadata = json.loads((carpeta / "models" / "model_metadata.json").read_text())
    cliente = MlflowClient((carpeta / "mlruns").as_uri())
    return {"carpeta": carpeta, "metadata": metadata, "cliente": cliente}


# Esta funcion sirve para dejar un registry con N versiones inventadas (sin entrenar nada)
def registry_con_versiones(tmp_path, cantidad):
    cliente = MlflowClient((tmp_path / "mlruns").as_uri())
    cliente.create_registered_model("churn-classifier")
    for _ in range(cantidad):
        cliente.create_model_version("churn-classifier", source="dummy")
    return cliente


# Esta funcion sirve para saber que version tiene un alias (como texto; el file store la da como int)
def version_con_alias(cliente, alias):
    return str(cliente.get_model_version_by_alias("churn-classifier", alias).version)


# --- helpers chicos ---


# Esta funcion sirve para comprobar que sin la variable el tracking es la carpeta mlruns/ local
def test_tracking_uri_por_defecto_es_mlruns_local(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert train.get_tracking_uri() == train.MLRUNS_PATH.as_uri()


# Esta funcion sirve para comprobar que MLFLOW_TRACKING_URI cambia el destino (por ejemplo DagsHub)
def test_tracking_uri_por_env(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://dagshub.com/x/y.mlflow")
    assert train.get_tracking_uri() == "https://dagshub.com/x/y.mlflow"


# Esta funcion sirve para comprobar el md5 de un archivo chico y que cambia si cambia el contenido
def test_calcular_md5_de_un_archivo(tmp_path):
    archivo = tmp_path / "a.csv"
    archivo.write_bytes(b"hola")
    assert train.calcular_md5(archivo) == "4d186321c1a7f0f354b297e8914ab240"
    archivo.write_bytes(b"chau")
    assert train.calcular_md5(archivo) != "4d186321c1a7f0f354b297e8914ab240"


# Esta funcion sirve para comprobar que el md5 del CSV de entrenamiento es el que registra DVC
def test_md5_del_csv_coincide_con_el_dvc():
    assert train.calcular_md5(train.CSV_PATH) == md5_del_dvc()


# Esta funcion sirve para comprobar que dentro de un repo git devuelve el commit completo (40 hex)
def test_git_commit_en_el_repo_es_un_hash():
    assert re.fullmatch(r"[0-9a-f]{40}", train.obtener_git_commit())


# Esta funcion sirve para comprobar el fallback "desconocido" cuando git no esta instalado
def test_git_commit_sin_git_es_desconocido(monkeypatch):
    def sin_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", sin_git)
    assert train.obtener_git_commit() == "desconocido"


# Esta funcion sirve para comprobar el fallback cuando git falla (por ejemplo, no es un repo)
def test_git_commit_con_git_fallando_es_desconocido(monkeypatch):
    def git_falla(*args, **kwargs):
        raise subprocess.CalledProcessError(128, "git")

    monkeypatch.setattr(subprocess, "run", git_falla)
    assert train.obtener_git_commit() == "desconocido"


# --- quality gate ---


# Esta funcion sirve para comprobar que con buen recall y buena precision el gate no dice nada
def test_gate_pasa_con_recall_y_precision_suficientes():
    train.verificar_gate({"recall": 0.80, "precision": 0.50}, tasa_churn=0.27)


# Esta funcion sirve para comprobar que con recall bajo el gate falla y dice por que
def test_gate_falla_con_recall_bajo():
    with pytest.raises(ValueError, match="recall"):
        train.verificar_gate({"recall": 0.60, "precision": 0.50}, tasa_churn=0.27)


# Esta funcion sirve para comprobar que si no le gana a "todos churn" el gate falla
def test_gate_falla_si_la_precision_no_supera_la_tasa_de_churn():
    with pytest.raises(ValueError, match="precision"):
        train.verificar_gate({"recall": 0.90, "precision": 0.27}, tasa_churn=0.27)


# --- alias ---


# Esta funcion sirve para comprobar que la primera version queda como champion y candidate
def test_primera_version_es_champion_y_candidate(tmp_path):
    cliente = registry_con_versiones(tmp_path, 1)
    assert train.asignar_alias(cliente, "churn-classifier", "1") == "champion"
    assert version_con_alias(cliente, "champion") == "1"
    assert version_con_alias(cliente, "candidate") == "1"


# Esta funcion sirve para comprobar que una version nueva es solo candidate y el champion no se mueve
def test_version_nueva_es_solo_candidate(tmp_path):
    cliente = registry_con_versiones(tmp_path, 2)
    train.asignar_alias(cliente, "churn-classifier", "1")
    assert train.asignar_alias(cliente, "churn-classifier", "2") == "candidate"
    assert version_con_alias(cliente, "champion") == "1"
    assert version_con_alias(cliente, "candidate") == "2"


# --- main completo ---


# Esta funcion sirve para comprobar que el entrenamiento escribe la metadata con las 13 claves
@pytest.mark.lento
def test_main_escribe_metadata_con_las_13_claves(entrenado):
    meta = entrenado["metadata"]
    assert set(meta) == CLAVES_METADATA
    assert meta["model_name"] == "churn-classifier"
    assert meta["experiment"] == "churn-entrega-final"
    assert meta["owner"] == "Berrone-Romeo"
    assert meta["dataset_path"] == "data/raw/customer_churn_historical.csv"
    assert meta["run_id"] != ""


# Esta funcion sirve para comprobar que el umbral guardado cumple el recall minimo y el gate
@pytest.mark.lento
def test_main_guarda_umbral_y_metricas_que_cumplen_el_gate(entrenado):
    meta = entrenado["metadata"]
    assert 0 < meta["threshold"] < 1
    assert meta["recall_at_threshold"] >= 0.75
    assert meta["precision_at_threshold"] > 0.27


# Esta funcion sirve para comprobar que la metadata guarda el md5 del dataset (el mismo del .dvc)
@pytest.mark.lento
def test_main_guarda_el_md5_del_dataset(entrenado):
    assert entrenado["metadata"]["dataset_md5"] == md5_del_dvc()


# Esta funcion sirve para comprobar que el registry tiene la version, sus tags y los dos alias
@pytest.mark.lento
def test_main_registra_version_alias_y_tags(entrenado):
    cliente = entrenado["cliente"]
    meta = entrenado["metadata"]
    version = cliente.get_model_version("churn-classifier", meta["model_version"])
    assert version.run_id == meta["run_id"]
    assert version.tags["dataset_version"] == meta["dataset_md5"]
    assert version.tags["git_commit"] == meta["git_commit"]
    assert version.tags["threshold"] == str(meta["threshold"])
    assert version.tags["owner"] == "Berrone-Romeo"
    assert meta["alias"] == "champion"
    for alias in ("champion", "candidate"):
        assert version_con_alias(cliente, alias) == meta["model_version"]


# Esta funcion sirve para comprobar que los runs siguen con las metricas a 0.5 y suman las del umbral
@pytest.mark.lento
def test_main_loguea_metricas_a_0_5_y_al_umbral(entrenado):
    metricas = entrenado["cliente"].get_run(entrenado["metadata"]["run_id"]).data.metrics
    for clave in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert clave in metricas
    assert metricas["recall_at_threshold"] == entrenado["metadata"]["recall_at_threshold"]
    assert metricas["precision_at_threshold"] == entrenado["metadata"]["precision_at_threshold"]


# Esta funcion sirve para comprobar que deja el joblib y la metadata, y ya no model_version.txt
@pytest.mark.lento
def test_main_deja_joblib_y_metadata_sin_version_txt(entrenado):
    carpeta_modelo = entrenado["carpeta"] / "models"
    assert (carpeta_modelo / "churn_pipeline.joblib").exists()
    assert (carpeta_modelo / "model_metadata.json").exists()
    # la version vive solo en la metadata
    assert not (carpeta_modelo / "model_version.txt").exists()


# Esta funcion sirve para comprobar que si el gate falla no queda ningun artefacto
@pytest.mark.lento
def test_main_con_gate_fallido_no_escribe_nada(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "models" / "churn_pipeline.joblib"))
    # con pocas filas corre rapido; un umbral de 0.999 no predice ningun churn -> recall 0
    chico = load_data().sample(1500, random_state=0)
    monkeypatch.setattr(train, "load_data", lambda: chico)
    monkeypatch.setattr(train, "elegir_umbral", lambda y_true, y_score, recall_minimo: 0.999)

    with pytest.raises(ValueError, match="recall"):
        train.main()

    assert not (tmp_path / "models").exists()
    cliente = MlflowClient((tmp_path / "mlruns").as_uri())
    assert cliente.search_registered_models() == []


# Esta funcion sirve para comprobar que el run del candidato deja matriz de confusion y reporte para inspeccionar
@pytest.mark.lento
def test_main_deja_matriz_y_reporte_en_el_run_del_candidato(entrenado):
    run_id = entrenado["metadata"]["run_id"]
    archivos = {a.path for a in entrenado["cliente"].list_artifacts(run_id)}
    assert {"confusion_matrix.png", "classification_report.json"} <= archivos


# Esta funcion sirve para comprobar que el modelo se guarda con signature e input_example
@pytest.mark.lento
def test_main_guarda_el_modelo_con_signature_e_input_example(entrenado, tmp_path):
    cliente = entrenado["cliente"]
    run_id = entrenado["metadata"]["run_id"]
    archivos = {a.path for a in cliente.list_artifacts(run_id, "model")}
    assert "model/input_example.json" in archivos
    mlmodel = cliente.download_artifacts(run_id, "model/MLmodel", str(tmp_path))
    assert "signature:" in open(mlmodel, encoding="utf-8").read()


# Esta funcion sirve para comprobar que los 6 runs llevan el commit, la version del dataset y la semilla
@pytest.mark.lento
def test_main_cada_run_lleva_commit_dataset_y_semilla(entrenado):
    cliente = entrenado["cliente"]
    meta = entrenado["metadata"]
    experimento = cliente.get_experiment_by_name(meta["experiment"])
    runs = cliente.search_runs([experimento.experiment_id])
    assert len(runs) == 6
    for run in runs:
        assert run.data.tags["git_commit"] == meta["git_commit"]
        assert run.data.tags["dataset_version"] == meta["dataset_md5"]
        assert run.data.params["random_state"] == "42"
