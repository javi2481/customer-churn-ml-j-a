"""Elegir el umbral de decision del modelo (funcion pura).

Recibe: las clases reales y las probabilidades de churn (no lee archivos).
Devuelve: el umbral con mayor precision que todavia llega al recall minimo.
Lo usa train.py, que le pasa probabilidades out-of-fold de train.
No se corre solo.
"""

from sklearn.metrics import precision_recall_curve


# Esta funcion sirve para elegir el umbral con mayor precision que cumpla el recall minimo
def elegir_umbral(y_true, y_score, recall_minimo=0.75):
    """Recibe las clases reales (0/1) y las probabilidades de churn.
    Devuelve el umbral con mayor precision que todavia detecta al menos recall_minimo de los que se van.
    Si hay empate de precision, gana el umbral mas alto.
    Si no hay positivos o ningun umbral llega al recall, levanta ValueError.
    Ejemplo: elegir_umbral(y, p, recall_minimo=0.80) -> 0.226
    """
    if sum(y_true) == 0:
        raise ValueError("No hay positivos en y_true: no se puede elegir un umbral")

    precision, recall, umbrales = precision_recall_curve(y_true, y_score)
    # la curva trae un punto extra al final (sin umbral): lo descartamos
    candidatos = [
        (p, u)
        for p, r, u in zip(precision[:-1], recall[:-1], umbrales)
        if r >= recall_minimo
    ]
    if not candidatos:
        raise ValueError(f"Ningun umbral logra recall >= {recall_minimo}")

    # tupla (precision, umbral): max desempata con el umbral mas alto
    return float(max(candidatos)[1])
