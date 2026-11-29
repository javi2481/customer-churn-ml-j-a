# Model card: churn-classifier v1

Una pagina con lo que hay que saber del modelo antes de usarlo: para que sirve, con que se entreno, como rinde y donde falla.
Los numeros salen de `models/model_metadata.json` y del test (20 % del historico, no se uso para entrenar ni para elegir el umbral).

## Identidad

| | |
|---|---|
| Modelo | `churn-classifier` **v1**, alias `champion` (Model Registry en DagsHub) |
| Algoritmo | `LogisticRegression(C=1.0)` dentro de un Pipeline de sklearn con el preprocessing |
| Run | `1446d8bff7954fb1b13421d142df3f38` (experimento `churn-entrega-final`) |
| Codigo | commit `2175980` |
| Datos | `data/raw/customer_churn_historical.csv`, md5 `178571792c566f067e3d16b5fb913026` (el mismo del `.dvc`) |
| Responsable | Berrone-Romeo (Rodolfo Berrone y Andrea Romeo) |
| Fecha | 29/11/2026 |

## Uso previsto

- **Para que:** ordenar a los clientes por riesgo de irse, para que el equipo de retencion llame primero a los que mas probabilidad tienen.
- **Quien lo usa:** un CRM o una campaña de retencion, por la API (`/predict`) o por lote (`scripts/score_batch.py`).
- **Para que NO:** decidir algo automatico sobre el cliente (precio, baja, credito). La salida es una prioridad para llamar, no una decision. Tampoco sirve para clientes de otra empresa o de otro rubro.

## Datos

- 7.043 clientes de una telco, 19 features (contrato, servicios, cargos, antiguedad, datos demograficos) y el target `Churn`. El 26,4 % se fue.
- Split 80/20 estratificado (`random_state=42`): 5.634 para entrenar y 1.409 para test.
- `customerID` no se usa para predecir.

## Rendimiento en test

Con el umbral de decision **0,226**: es `CHURN` si la probabilidad es 0,226 o mas.

| Metrica | Valor |
|---|---|
| Recall | **0,769**: encuentra 286 de los 372 que se fueron |
| Precision | 0,469: de los 610 que marca como `CHURN`, 286 se fueron de verdad |
| F1 | 0,582 |
| ROC-AUC | 0,812 (no depende del umbral) |

| | Predijo NO_CHURN | Predijo CHURN |
|---|---:|---:|
| **Se quedo** | 713 | 324 (llamada de mas) |
| **Se fue** | 86 (no avisamos) | 286 |

**Por que este umbral:** un cliente que se va y no avisamos cuesta mas que una llamada de mas. El umbral se eligio con validacion cruzada solo en train, buscando recall 0,80, y el quality gate exige recall de al menos 0,75 en test y precision mayor que la tasa de churn. Con el corte clasico de 0,5 el recall era 0,449.

`risk_level`: `LOW` por debajo del umbral, `MEDIUM` hasta 0,70 y `HIGH` desde 0,70.

## Limitaciones y riesgos

- **No sabemos como rinde en produccion.** El lote nuevo tiene drift en 11 de 19 columnas y no trae `Churn`. Hay que esperar las etiquetas reales (ver [monitoring/ANALISIS_DRIFT.md](monitoring/ANALISIS_DRIFT.md)).
- **Muchas llamadas de mas.** Mas de la mitad de los marcados como `CHURN` no se iban a ir. Esta bien si llamar es barato; si no, hay que subir el umbral.
- **Recall cerca del minimo** (0,769 contra 0,75): con datos nuevos puede quedar abajo.
- **Atributos sensibles.** El modelo usa `gender` y `SeniorCitizen` como features, y no medimos si rinde distinto por grupo. Antes de un uso real habria que revisarlo, o sacarlas si no aportan.
- **Probabilidades sin calibrar.** Sirven para ordenar clientes, no como "probabilidad exacta" de que se vaya.

## Como se actualiza

Se reentrena a mano cuando hay datos nuevos con `Churn` (ver [RUNBOOK.md](RUNBOOK.md), "Reentrenar y publicar un modelo nuevo").
Cada version nueva actualiza esta pagina. Desde el proximo entrenamiento, el run del candidato guarda tambien la matriz de confusion y el reporte por clase en MLflow.
