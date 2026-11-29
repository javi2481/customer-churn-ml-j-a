"""Metricas de los modelos.

Aca no se entrena: solo se mira que tan bien salio el test.
Accuracy sola no sirve (el dummy ya acierta ~74% sin detectar churn).
En este negocio nos importa mas el recall.

Recibe: el modelo y el test (o las clases reales y las probabilidades).
Devuelve: diccionarios de metricas; no escribe nada.
Lo usan train.py y los tests. No se corre solo.
"""

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# Esta funcion sirve para calcular las metricas del modelo sobre test
def evaluate_model(model, X_test, y_test):
    """Recibe un modelo ya entrenado y el test; usa el corte fijo de 0.5.

    Devuelve un dict con accuracy, precision, recall, f1 y roc_auc.
    zero_division=0: si no predice ningun churn, precision queda 0.
    """
    pred = model.predict(X_test)
    # probabilidad de clase 1 (churn) para el ROC-AUC
    proba = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
    }


# Esta funcion sirve para mostrar las metricas de un modelo por consola
def print_metrics(nombre, metrics):
    """Recibe el nombre del modelo y el dict de evaluate_model; solo imprime."""
    print(f"\n{nombre}")
    print("accuracy:", round(metrics["accuracy"], 3))
    print("precision:", round(metrics["precision"], 3))
    print("recall:", round(metrics["recall"], 3))
    print("f1:", round(metrics["f1"], 3))
    print("roc_auc:", round(metrics["roc_auc"], 3))


# Esta funcion sirve para calcular precision, recall y f1 con un umbral elegido (no el 0.5 fijo)
def metricas_con_umbral(y_true, y_score, umbral):
    """Recibe las clases reales, las probabilidades de churn y el umbral.

    Es churn si probabilidad >= umbral. Devuelve un dict con precision, recall y f1.
    Ejemplo: y_true=[1, 0], y_score=[0.4, 0.2], umbral=0.3 -> recall 1.0.
    """
    pred = [1 if p >= umbral else 0 for p in y_score]
    return {
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
    }
