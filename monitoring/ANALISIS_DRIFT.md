# Analisis de Data Drift

Comparamos los datos con los que se entreno el modelo contra un lote que simula produccion,
para ver si los clientes de hoy se siguen pareciendo a los del entrenamiento.

| | Archivo | Filas | Trae `Churn` |
|---|---|---|---|
| **Referencia** | `data/raw/customer_churn_historical.csv` | 7.043 | Si |
| **Actual (produccion)** | `data/production/customer_churn_current.csv` | 2.500 | No |

El lote actual viene en el paquete de datos del curso y esta reservado para esta etapa: no se uso para entrenar.

## Como reproducirlo

```bash
# 1. reporte de Evidently (entorno aparte, ver requirements-monitoring.txt)
python -m venv .venv-monitoring
.venv-monitoring\Scripts\pip install -r requirements-monitoring.txt
.venv-monitoring\Scripts\python -m monitoring.drift_report
#    -> reports/drift_report.html y reports/drift_summary.json

# 2. efecto sobre las predicciones (con el .venv de la API)
.venv\Scripts\python -m monitoring.prediction_drift
```

Evidently usa **Wasserstein** para las numericas y **Jensen-Shannon** para las categoricas.
Una columna tiene drift si su distancia supera 0,1 (valor por defecto de Evidently).

## 1. Que variables cambiaron

Evidently detecto drift en **11 de 19 columnas** (58 %), por lo que marca drift a nivel dataset.

| Variable | Referencia | Actual | Score |
|---|---|---|---|
| `MonthlyCharges` (media) | 68,2 | **80,3** | 0,49 |
| `tenure` (media) | 35,2 meses | **26,2 meses** | 0,48 |
| `tenure` <= 12 meses | 14,7 % | **25,6 %** | |
| `TotalCharges` (media) | 2.312 | 2.044 | 0,17 |
| `InternetService` = Fiber optic | 44,9 % | **58,6 %** | 0,12 |
| `InternetService` = No | 22,0 % | 11,4 % | |
| `Contract` = Month-to-month | 54,1 % | **66,5 %** | 0,11 |
| `Contract` = Two year | 24,4 % | 13,5 % | |
| `OnlineSecurity`, `TechSupport` = No | 45,5-47,0 % | 59,9 % | 0,11-0,12 |
| `StreamingTV`, `StreamingMovies` = Yes | 38,4-38,7 % | 51,4-52,6 % | 0,12 |

**Sin drift:** `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`,
`PaperlessBilling` y `PaymentMethod` (aunque `Electronic check` sube de 33,9 % a 43,5 %, queda en 0,074, debajo del umbral).

**Calidad de datos:** no hay categorias nuevas, no hay valores fuera de rango (`tenure` 0-72, `MonthlyCharges` 18-118,7)
y los faltantes de `TotalCharges` siguen siendo pocos (19 de 2.500). La API aceptaria todos los registros.

## 2. Magnitud y relevancia

No es ruido: los cambios van todos en la **misma direccion** y describen un tipo de cliente distinto.
Hay mas clientes **nuevos**, con **contrato mes a mes**, **fibra optica**, **sin servicios de seguridad/soporte** y que **pagan mas por mes**.

`TotalCharges` baja aunque `MonthlyCharges` sube: es coherente, porque los clientes son mas nuevos y acumularon menos meses de pago.

Es relevante porque esos son justamente los segmentos que mas abandonaban en el historico:

| Segmento | Churn historico |
|---|---|
| Contrato Month-to-month | 38,7 % (vs 9,0 % en Two year) |
| Fiber optic | 40,3 % (vs 7,6 % sin internet) |
| Electronic check | 31,1 % |

## 3. Impacto sobre el modelo

Pasamos los dos lotes por el modelo en produccion (`churn-classifier` v1, umbral de decision 0,226: un cliente es CHURN si su probabilidad llega a ese valor):

| | Referencia | Actual |
|---|---|---|
| % predicho CHURN | 44,2 % | **73,8 %** |
| Probabilidad media | 0,263 | **0,456** |
| Riesgo LOW (no llega al umbral) | 55,8 % | 26,2 % |
| Riesgo MEDIUM (umbral a 0,70) | 37,3 % | 50,6 % |
| Riesgo HIGH | 6,9 % | **23,2 %** |

Con el umbral 0,226 el modelo marca como CHURN a casi la mitad de la referencia (44,2 %, y en el historico abandona el 26,5 %): el umbral esta bajo a proposito para detectar al menos 3 de cada 4 abandonos, a costa de precision. En el lote actual predice **73,8 %, casi 1,7 veces mas** (con el 0,5 de antes, 18,6 % a 45,6 %: mas del doble). La probabilidad media y el riesgo HIGH (desde 0,70) no dependen del umbral: sigue siendo el mismo desplazamiento hacia clientes mas riesgosos. El riesgo LOW es justo lo que no llega al umbral, asi un cliente CHURN nunca sale como LOW. Hay dos lecturas posibles y **con estos datos no podemos saber cual es la correcta**:

1. **El modelo tiene razon:** entraron mas clientes de perfil riesgoso y de verdad se van a ir mas. El modelo esta haciendo su trabajo.
2. **El modelo se equivoca:** la relacion entre las variables y el abandono cambio (por ejemplo, la fibra ahora es mas barata o mejor),
   y el modelo sobreestima el riesgo.

Detectar Data Drift **no es lo mismo que detectar degradacion de performance**.
Para medir performance necesitamos la etiqueta real (`Churn`) y el lote de produccion no la trae:
el abandono se conoce semanas o meses despues (latencia de etiquetas).

## 4. Accion propuesta

**No reentrenar ahora.** Reentrenar sin etiquetas no tiene con que hacerse, y reentrenar "porque hay drift" podria empeorar el modelo.

1. **Investigar** (ya): consultar con negocio si hubo una campaña de captacion, un cambio de precios o un plan nuevo de fibra.
   Un cambio de perfil de esta magnitud suele tener una causa conocida.
2. **Avisar a quien usa las predicciones:** si el equipo de retencion trabaja sobre los HIGH, su volumen se triplica (6,9 % a 23,2 %).
3. **Medir performance cuando lleguen las etiquetas:** juntar el `Churn` real de estos 2.500 clientes y calcular recall/precision.
   Si el recall se mantiene y la precision cae, el modelo esta sobreestimando (lectura 2).
4. **Recien ahi decidir:** si la performance cayo, reentrenar incluyendo los datos nuevos con etiqueta (y registrar la nueva version en el Model Registry).
   Si no cayo, no actuar y seguir monitoreando.

## Limitaciones

- El dataset es sintetico: el drift fue construido para el curso y no tiene una causa real detras.
- El umbral 0,1 es el de Evidently por defecto; con otro umbral cambia la cantidad de columnas con drift, no la conclusion.
- Comparamos un solo lote contra la referencia. En produccion se compararia por ventanas (por ejemplo, semanal) para ver la tendencia.
- El panel "Distribucion de probabilidad de churn" de Grafana muestra en vivo el mismo efecto del punto 3, pero solo para las requests que recibe la API.
