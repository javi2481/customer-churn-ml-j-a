# customer-churn-ml-j-a

Prediccion de abandono de clientes (churn).

| | |
|---|---|
| **Institucion** | ISTEA |
| **Materia** | Laboratorio de Mineria de Datos |
| **Año / cuatrimestre** | 2026 — 2.º cuatrimestre |
| **Equipo** | Rodolfo Berrone y Andrea Romeo |
| **Entrega** | Entrega final · las anteriores estan en los tags `entrega-1`, `entrega-2` y `entrega-2-correccion` |
| **En vivo** | http://100.57.144.255:8000 (pagina de inicio con links a `/docs`, `/health` y `/metrics`; ver [Deploy en Linux](#deploy-en-linux-aws-lightsail)) |

Clasificacion binaria: estimar si un cliente de telecomunicaciones se va (`Churn`).

## En 5 lineas

1. **Problema:** una telco pierde clientes y quiere llamar antes a los que estan por irse. El modelo marca a cada cliente como `CHURN` o `NO_CHURN`, con su probabilidad y un nivel de riesgo.
2. **Que priorizamos:** el recall (no dejar pasar a los que se van), por eso el umbral no es 0.5 sino 0,226, elegido con validacion cruzada.
3. **Probarlo:** en vivo en http://100.57.144.255:8000/docs, o en local con `docker compose up` y `POST /predict` con un JSON de `examples/` (ver [Docker](#docker)).
4. **Reproducirlo:** `pip install -r requirements.txt`, `dvc pull`, `pytest` y `python -m src.training.train` (ver [Reproducir el entrenamiento](#reproducir-el-entrenamiento)).
5. **Operarlo:** logs, metricas, Grafana y drift en [Observabilidad](#observabilidad-entrega-final); muchos clientes de una vez con `python -m scripts.score_batch`.

## Como funciona

Asi viajan los datos de punta a punta: del CSV al modelo, del modelo a la API y de la API al monitoreo.

```mermaid
flowchart LR
    subgraph DATOS["1. Datos (DVC + DagsHub)"]
        A[("data/raw/<br/>historico con Churn")]
        A2[("data/production/ y<br/>data/scoring/<br/>clientes nuevos")]
    end

    subgraph TRAIN["2. Entrenamiento"]
        B["src/training/train.py<br/>split, preprocessing,<br/>6 runs, umbral por CV,<br/>quality gate"]
        C[("MLflow en DagsHub<br/>runs + Registry<br/>churn-classifier")]
    end

    subgraph MODELO["3. Modelo (DVC)"]
        D[/"models/<br/>churn_pipeline.joblib<br/>+ model_metadata.json"/]
    end

    subgraph USO["4. Uso del modelo"]
        E["app/ (FastAPI)<br/>/health y /predict"]
        F["scripts/score_batch.py<br/>lote a CSV"]
    end

    subgraph MONITOREO["5. Monitoreo"]
        G["logs con request_id<br/>+ logs/requests.jsonl"]
        H["/metrics -> Prometheus<br/>-> Grafana + alertas"]
        I["monitoring/drift_report.py<br/>Evidently"]
    end

    J(["GitHub Actions<br/>tests + imagen<br/>-> GHCR"])

    A --> B
    B -->|registra| C
    B -->|si pasa el gate| D
    D --> E
    D --> F
    A2 --> F
    E --> G
    E --> H
    A --> I
    A2 --> I
    D -.->|va adentro de la imagen| J

    classDef datos fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef train fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef modelo fill:#fef9c3,stroke:#ca8a04,color:#713f12
    classDef uso fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef mon fill:#f3e8ff,stroke:#9333ea,color:#581c87
    classDef ci fill:#cffafe,stroke:#0891b2,color:#164e63

    class A,A2 datos
    class B,C train
    class D modelo
    class E,F uso
    class G,H,I mon
    class J ci
```

### Que hace cada parte

| Parte | Donde | Que hace |
|---|---|---|
| **1. Datos** | `data/` (con `dvc pull`) | El historico (con `Churn`) entrena el modelo. Los lotes sin `Churn` simulan produccion: uno se compara para el drift y el otro se predice por lote. |
| **2. Entrenamiento** | `src/` | `train.py` separa train/test, preprocesa, corre 6 modelos y los anota en MLflow. Elige el umbral con validacion cruzada solo en train y, si el candidato (logreg) pasa el quality gate en test, lo registra en el Registry con tags y alias. |
| **3. Modelo** | `models/` (con `dvc pull`) | El Pipeline entrenado y `model_metadata.json`, la unica fuente de version, umbral y linaje (run, commit, md5 del dataset). |
| **4. Uso** | `app/`, `scripts/score_batch.py` | La API valida el JSON con Pydantic y devuelve `prediction`, `probability`, `risk_level`, `model_version` y `request_id`. El scoring por lote hace lo mismo para un CSV entero, con la misma funcion. |
| **5. Monitoreo** | `app/observability.py`, `monitoring/` | Logs con `request_id`, metricas para Prometheus y Grafana con alertas, log JSONL de requests y reporte de drift con Evidently. |
| **CI/CD** | `.github/workflows/` | En cada PR: `dvc pull`, tests, imagen y prueba de `/health` y `/predict`. Con un tag `vX.Y.Z`: publica la imagen en GHCR. |

### Que devuelve la API

| Caso | Codigo |
|---|---|
| Todo bien | `200` |
| JSON mal (falta un campo, tipo o valor incorrecto, monto negativo) | `422` |
| No esta el modelo o `model_metadata.json` | `503` |

## Estructura

Cada carpeta tiene una sola responsabilidad. El nombre de la carpeta dice que hay adentro.

```text
customer-churn-ml-j-a/
├── data/                # datos versionados con DVC (no estan en Git)
│   ├── raw/             #   historico con Churn: entrena el modelo
│   ├── production/      #   lote "de produccion" sin Churn: se compara para drift
│   └── scoring/         #   lote del curso para predecir por lotes
├── notebooks/           # exploracion (EDA y comparacion de modelos)
├── src/                 # logica de ML, sin nada de HTTP
│   ├── config.py        #   columnas y rutas que comparte todo el proyecto
│   ├── data/            #   leer el CSV y separar train/test
│   ├── features/        #   preprocessing (imputar, one-hot, escalar)
│   ├── training/        #   entrenar, anotar en MLflow (con linaje) y guardar modelo + metadata
│   ├── evaluation/      #   metricas y eleccion del umbral de decision
│   └── inference/       #   cargar el modelo y predecir (un cliente o un lote)
├── app/                 # la API (FastAPI): endpoints, contratos y observabilidad
│   └── static/          #   index.html: la pagina de inicio (GET /) con diagramas y links
├── models/              # modelo entrenado (versionado con DVC)
├── monitoring/          # vigilar el sistema: Prometheus, Grafana y drift con Evidently
├── scripts/             # herramientas que se corren a mano (scoring por lote, generar trafico)
├── tests/               # pytest; el prefijo dice que capa prueba (test_api_*, test_inference_*...)
├── examples/            # payloads del curso para /predict
├── .github/workflows/   # CI (tests + imagen) y release (GHCR)
├── reports/             # lo que generan los scripts (no se sube a Git)
├── logs/                # requests de la API en JSONL, si se activa REQUEST_LOG_PATH (no se sube a Git)
├── RUNBOOK.md           # como operar el servicio (levantar, logs, actualizar, reentrenar)
├── GUION_VIDEO.md       # guion de la presentacion final
├── MODEL_CARD.md        # el modelo en una pagina: uso previsto, metricas, umbral y limitaciones
├── Dockerfile
├── compose.yaml         # la API sola
├── compose.monitoring.yaml  # suma Prometheus y Grafana
├── requirements.txt     # dependencias del proyecto
└── requirements-monitoring.txt  # Evidently, en un entorno aparte
```

## Convenciones del proyecto

Reglas para que el proyecto se entienda sin saltar de archivo en archivo. Valen para todo lo que se agregue.

1. **Cada cosa en su lugar.** Logica de ML en `src/`, API en `app/`, monitoreo en `monitoring/`, herramientas manuales en `scripts/`, pruebas en `tests/`. Si algo nuevo no encaja claro en una carpeta, hay que repensarlo.
2. **El nombre dice que hace.** Un archivo se entiende por su nombre (`drift_report.py`, `generate_traffic.py`). Los tests llevan el prefijo de la capa que prueban: `test_api_*`, `test_inference_*`, `test_data_*`, `test_features_*`, `test_training_*`, `test_evaluation_*`, `test_scripts_*`, `test_monitoring_*`.
3. **Cada archivo se explica arriba.** Un encabezado corto: que hace, de donde toma los datos, a donde deja el resultado y como se corre.
4. **La documentacion va en el mismo cambio.** Si se agrega una pieza, se actualiza este README (estructura y seccion que corresponda) en el mismo PR.
5. **Codigo limpio y simple.** Una funcion hace una cosa y lleva arriba `# Esta funcion sirve para ...`. No se mezclan responsabilidades (por ejemplo, la observabilidad esta aparte de los endpoints). Sin codigo muerto, comentado ni `print` de prueba. La solucion mas simple que funcione.

## Dataset

`data/raw/customer_churn_historical.csv`: 7.043 clientes, 19 features y el target `Churn` (`Yes`/`No`). Esta versionado con DVC en [DagsHub](https://dagshub.com/javi2481/customer-churn-ml-j-a), no en Git.

El repo de DagsHub es publico, pero DagsHub pide iniciar sesion para ver cualquier pagina (sirve entrar con la cuenta de GitHub). Ahi estan los datos, los runs de MLflow y el Model Registry.

Preparacion: `TotalCharges` pasa a numero (vacio queda como faltante), split 80/20 estratificado con `random_state=42` y, adentro del Pipeline, mediana + escalado para las numericas y moda + one-hot para las categoricas. Como el preprocessing va en el Pipeline, el train y la API hacen exactamente lo mismo.

### Configurar el remote (una vez por maquina)

El `.dvc/config` del repo ya apunta al storage. Falta autenticar en local con un token de DagsHub (Settings → Access → Tokens):

```bash
dvc remote modify origin --local access_key_id <TOKEN>
dvc remote modify origin --local secret_access_key <TOKEN>
```

Eso se guarda en `.dvc/config.local` (no se sube a Git).

## Candidato oficial

Notebooks: [01_eda.ipynb](notebooks/01_eda.ipynb) (exploracion de los datos) y [02_exploracion_modelos.ipynb](notebooks/02_exploracion_modelos.ipynb) (comparacion de modelos).

Fuente de verdad: metricas del notebook ejecutado `notebooks/02_exploracion_modelos.ipynb` (split 80/20, `random_state=42`, `stratify=y`).

**Candidato:** `LogisticRegression(C=1.0, max_iter=1000, random_state=42)` dentro del Pipeline de preprocessing.

| modelo | accuracy | precision | recall | f1 | roc_auc |
|---|---:|---:|---:|---:|---:|
| baseline (`most_frequent`) | 0.736 | 0.000 | 0.000 | 0.000 | 0.500 |
| **logreg C=1 (candidato)** | **0.794** | 0.663 | **0.449** | **0.535** | **0.812** |
| random forest 100 | 0.783 | 0.642 | 0.401 | 0.493 | 0.790 |

Esta tabla (entrega 1) esta medida con el umbral 0.5. La API usa otro umbral (hoy 0.226, ver [Reproducir el entrenamiento](#reproducir-el-entrenamiento)): con ese umbral el recall en test es 0.769 y la precision 0.469.

![Recall por modelo](notebooks/figuras/recall_por_modelo.png)

Nos importa sobre todo el **recall**: un falso negativo (cliente que se va y el modelo no avisa) cuesta mas que un falso positivo (llamar de mas).

- El baseline siempre predice “no se va”. Accuracy ~74%, recall 0. Por eso Accuracy no decide.
- Logreg gana a RF en recall, F1 y ROC-AUC.
- `class_weight='balanced'` corre como run `logreg_balanced` en MLflow (uno de los 6), pero **no es el candidato**: el candidato sigue siendo `logreg_C1`, con el umbral ajustado para recall.

El detalle (graficos y matriz) esta en [02_exploracion_modelos.ipynb](https://github.com/javi2481/customer-churn-ml-j-a/blob/main/notebooks/02_exploracion_modelos.ipynb).

## Reproducir el entrenamiento

Instalar dependencias:

```bash
pip install -r requirements.txt
```

Incluye `dvc[s3]` para poder hacer `dvc pull` contra el remote de DagsHub.

Recuperar datos y modelo (con `dvc status` se comprueba que esten al dia):

```bash
dvc pull
```

Ejecutar el entrenamiento:

```bash
python -m src.training.train
```

El entrenamiento deja registrados los experimentos en MLflow (experimento `churn-entrega-final`) y genera en `models/`:

- `churn_pipeline.joblib` — el modelo candidato
- `model_metadata.json` — la unica fuente de version, umbral y linaje del modelo (la API lee todo de aca): version del Model Registry, alias, `run_id`, `git_commit`, `dataset_md5`, `threshold`, recall y precision con ese umbral, fecha y dueño

**Umbral y quality gate.** El umbral de decision no es 0.5: se elige con validacion cruzada solo sobre train (el test no se mira para elegirlo). Se busca recall 0.80 en train, 5 puntos arriba del minimo, porque el recall varia entre folds (de 0.72 a 0.80 con el mismo umbral): con ese margen, en datos nuevos el caso malo sigue llegando a 0.75. El primer intento apuntaba a 0.75 justo y el quality gate lo freno (recall 0.71 en test). Despues se mide en test y el modelo solo se guarda si el recall es >= 0.75 y la precision supera la tasa de churn. Si no pasa, el train termina con error y no deja nada: ni joblib, ni metadata, ni version en el Registry. Las metricas de la tabla de arriba siguen siendo a 0.5; las del umbral van aparte en el run (`recall_at_threshold`, `precision_at_threshold`, `f1_at_threshold`).

**Donde se guardan los runs.** Por defecto en `mlruns/` (local). Se miran con `mlflow ui --backend-store-uri ./mlruns`; los de DagsHub, en la pestaña *Experiments* del repo. Para mandarlos a DagsHub se definen variables de entorno antes de correr el train (nunca van en el codigo):

```bash
export MLFLOW_TRACKING_URI=https://dagshub.com/javi2481/customer-churn-ml-j-a.mlflow
export MLFLOW_TRACKING_USERNAME=<usuario de DagsHub>
export MLFLOW_TRACKING_PASSWORD=<token de DagsHub>
export PYTHONUTF8=1   # en Windows: MLflow imprime emojis y la consola cp1252 falla sin esto
python -m src.training.train
```

Antes de entrenar, commitear todo: el `git_commit` que queda en la metadata es el del momento del train. Despues, subir el modelo nuevo con `dvc add models` y `dvc push`.

**Que queda en cada run.** Parametros, metricas, `random_state` y los tags `git_commit` y `dataset_version`. El modelo se guarda con `signature` (columnas y tipos de entrada) e `input_example`. El run del candidato suma la matriz de confusion (`confusion_matrix.png`) y el reporte por clase (`classification_report.json`) con su umbral, aunque el quality gate falle. Esto rige desde el proximo entrenamiento: el run de v1 es anterior.

**Trazabilidad en el Registry.** Cada version de `churn-classifier` lleva los tags `dataset_version` (md5 del CSV, igual al del `.dvc`), `git_commit`, `threshold` y `owner`. Siempre recibe el alias `candidate`; el alias `champion` (el que esta en uso) se asigna solo la primera vez, despues se promueve a mano.

**Por que la API no carga `models:/churn-classifier@champion`.** En clase se cargo el modelo por alias desde el Registry. Aca la API usa el joblib que viene con DVC y queda adentro de la imagen: asi el servicio arranca sin red ni credenciales de DagsHub, y la imagen publicada siempre trae el mismo modelo. El vinculo con el Registry no se pierde: `model_metadata.json` (y `/health`) dicen la version, el alias y el run.

El modelo en uso es `churn-classifier` **v1** en [DagsHub](https://dagshub.com/javi2481/customer-churn-ml-j-a.mlflow). Antes los runs se guardaban solo en local (ahi era v2); al pasar el tracking a DagsHub el Registry arranco de cero. Es el mismo algoritmo y la misma semilla.

## API de inferencia (entrega 2)

La capa de inferencia carga el mismo joblib del candidato:

```text
python -m src.inference.predict examples/predict_request_valid.json
```

API con FastAPI (Swagger en `/docs`):

```text
uvicorn app.main:app --reload --port 8000
```

- `GET /` — pagina de inicio (`app/static/index.html`, modo oscuro): el estado en vivo de `/health` formateado (version de la app, del modelo y su linaje), que resuelve el proyecto, cards para probar la API (`/predict` directo en Swagger, `/docs`, `/health`, `/metrics`) y para el monitoreo (Grafana `:3000`, alertas de Prometheus `:9090`, drift y el repo) y los diagramas de flujo. Es un HTML con CSS; usa JavaScript solo para leer `/health`, armar los links a Grafana y Prometheus con el host actual y dibujar los diagramas (Mermaid). No aparece en Swagger porque no es parte del contrato de la API
- `GET /health` — si el servicio responde y de donde sale el modelo cargado (todo se lee de `models/model_metadata.json`)
- `POST /predict` — body = `examples/predict_request_valid.json`
- Respuesta: `prediction`, `probability`, `risk_level` (`LOW`/`MEDIUM`/`HIGH`), `model_version` y `request_id` (el mismo del header `X-Request-ID`: con el se encuentra la prediccion en los logs)

`prediction` es `CHURN` si `probability` >= `threshold` (el umbral de la metadata, hoy 0.226). `risk_level` usa el mismo umbral: `LOW` si no llega al umbral (NO_CHURN), `MEDIUM` desde el umbral hasta 0.70 y `HIGH` desde 0.70. Asi un cliente `CHURN` nunca sale con riesgo `LOW`.

Ejemplo de `GET /health`: `app_version` es la version de la imagen que esta corriendo (la pone el release; en un build local dice `dev`), el `run_id` es el de DagsHub, el `git_commit` el del codigo con que se entreno y el `dataset_md5` el del `.dvc` del CSV. Asi, de una prediccion se sabe que version de la aplicacion y que modelo la generaron.

```json
{
  "status": "ok",
  "model_loaded": true,
  "app_version": "1.0.3",
  "model_version": "1",
  "alias": "champion",
  "run_id": "1446d8bff7954fb1b13421d142df3f38",
  "git_commit": "217598048ff3c51ec221a5eb5100d8df813a179e",
  "dataset_md5": "178571792c566f067e3d16b5fb913026",
  "threshold": 0.22600251803082294,
  "trained_at": "2026-11-29T16:33:13.566285+00:00"
}
```

Los ejemplos de payload vienen del paquete de datos del curso (`examples/`).

`TotalCharges` es opcional: puede venir `null` o no venir. Pasa con los clientes nuevos (`tenure = 0`), que todavia no tienen total acumulado. El pipeline lo completa con la mediana que aprendio en el entrenamiento.

`MonthlyCharges` y `TotalCharges` no pueden ser negativos.

Si el JSON esta mal (falta un campo, tipo incorrecto, valor que no existe o monto negativo) la API devuelve `422`.
Si no esta el modelo o `model_metadata.json`, `/health` y `/predict` devuelven `503`. En la practica la API ni arranca sin ellos (los carga al iniciar): el `503` es la red de seguridad.

## Tests

```bash
pytest
```

Que prueban (el prefijo dice la capa):

| Archivo | Que prueba |
|---|---|
| `test_data_schema.py` | columnas y tipos del dataset |
| `test_features_preprocessing.py` | el preprocessing (faltantes, split sin target ni id) |
| `test_inference_model.py` | que el modelo exista y se pueda cargar |
| `test_inference_predict.py` | una prediccion valida, tipos de la respuesta, umbrales de `risk_level`, y que `CHURN` dependa del umbral de la metadata (0.3 vs 0.5) y la version salga de ella |
| `test_api_health.py` | `/health` con la version de la app (`APP_VERSION`) y el linaje de la metadata (version, alias, run, commit, md5, umbral) y `503` si falta el modelo o la metadata |
| `test_api_predict.py` | `/predict` con datos validos e invalidos (422), `TotalCharges` nulo o ausente (200), montos negativos (422), el umbral de la metadata, el `request_id` en el JSON, los cortes de `risk_level` con valores fijos y que sin modelo de `503` y si el pipeline rechaza los datos de `422` (no `500`) |
| `test_api_landing.py` | que `/` devuelva la pagina de inicio en HTML, con links a `/docs`, `/health`, `/metrics`, a probar `/predict` en Swagger y a Grafana y Prometheus, que cada card abra en una pestana nueva, los 3 diagramas Mermaid y fuera de Swagger |
| `test_api_lifespan.py` | que la API cargue el modelo y la metadata al arrancar y no arranque si falta alguno |
| `test_api_logging.py` | que cada request tenga su `request_id` y que el log traiga resultado, duracion y version |
| `test_api_metrics.py` | que `/metrics` responda y que las metricas suban con cada request |
| `test_scripts_traffic.py` | el generador de trafico y la demora simulada |
| `test_scripts_score_batch.py` | que el lote completo de `scoring_batch.csv` se puntue, que cada fila de lo mismo que `predict_churn` y que una columna faltante corte sin escribir salida |
| `test_api_request_log.py` | que con `REQUEST_LOG_PATH` cada `/predict` deje una linea JSONL sin `customerID`, que sin la variable no se cree nada, que pandas lo lea y que si no se puede escribir `/predict` responda igual |
| `test_monitoring_prediction_drift.py` | que `prediction_drift` cuente CHURN con el umbral que recibe (y no con el 0.5 del modelo) |
| `test_config.py` | que las columnas de `src/config.py` coincidan con el schema de la API |
| `test_compose.py` | que `compose.yaml` use una version fija de la imagen (`IMAGE_TAG` con valor por defecto) y no `latest`, que los tres servicios tengan `restart: unless-stopped` y que la contrasena de admin de Grafana salga del `.env` |
| `test_api_schema_consistency.py` | que el schema acepte todas las categorias del historico y todas las filas de `scoring_batch.csv` |
| `test_evaluation_threshold.py` | `elegir_umbral`: mayor precision con recall minimo, empates y errores |
| `test_evaluation_metrics.py` | `metricas_con_umbral`: precision y recall con un umbral distinto de 0.5 |
| `test_training_train.py` | el train con MLflow en carpeta temporal: metadata de 13 claves, md5 igual al `.dvc`, tags y alias, linaje y semilla en los 6 runs, matriz de confusion, reporte y `signature` en el candidato, `git_commit` "desconocido" sin git y quality gate que frena sin guardar nada (tarda ~1 min) |
| `test_training_quality_gate.py` | que el modelo de `models/` cumpla recall >= 0.75 y precision > tasa de churn; se saltea si todavia no hay `model_metadata.json` |

Para correrlos hace falta bajar el dataset y el modelo con `dvc pull`.

- `pytest -m "not lento"` — la vuelta rapida mientras se trabaja (~3 s): se saltea los tests que entrenan el modelo de verdad (`test_main_*` de `test_training_train.py`, ~1 min)
- `pytest` — corre todo, lo mismo que hace el CI

## Docker

La forma mas simple: bajar la imagen ya publicada en GHCR, que trae el modelo adentro. No hace falta entrenar ni bajar nada con DVC.

```bash
docker compose up
```

`compose.yaml` usa una version fija, no `latest`: `ghcr.io/javi2481/customer-churn-ml-j-a:${IMAGE_TAG:-1.0.3}`, o sea la `1.0.3` (release [v1.0.3](https://github.com/javi2481/customer-churn-ml-j-a/releases/tag/v1.0.3)) si no se dice otra cosa. Para correr otra version se pone `IMAGE_TAG=X.Y.Z` en un archivo `.env` al lado del compose (ver el [RUNBOOK](RUNBOOK.md)). Si no se puede bajar, Docker la arma desde el `Dockerfile`.

Para armarla con el codigo y el modelo locales:

```bash
dvc pull                   # baja datos y modelo desde DagsHub
docker compose up --build
```

El modelo (`models/`) esta versionado con DVC, igual que los datos: no hace falta entrenar para tenerlo. Si se reentrena (`python -m src.training.train`), hay que subir la version nueva con `dvc add models` y `dvc push`.

Probarla (en otra terminal):

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @examples/predict_request_valid.json
```

Swagger: http://localhost:8000/docs

Ver si el contenedor esta sano:

```bash
docker compose ps
```

En `STATUS` tiene que aparecer `(healthy)`. Docker le pregunta a `/health` cada 30 segundos; si falla 3 veces seguidas, lo marca `(unhealthy)`. Con `restart: unless-stopped`, si se cae el proceso o se reinicia el host la API vuelve a levantarse sola (por estar `unhealthy` no se reinicia: eso se hace a mano, ver el [RUNBOOK](RUNBOOK.md)).

Ver logs y apagar:

```bash
docker compose logs
docker compose down
```

## CI/CD (GitHub Actions)

Dos workflows en `.github/workflows/`:

| Workflow | Cuando corre | Que hace |
|---|---|---|
| `ci.yml` | en cada push a `main` y en cada PR | `dvc pull` (datos y modelo), `pytest`, arma la imagen y prueba `/health` y `/predict` |
| `release.yml` | al subir un tag `vX.Y.Z` | corre los tests, publica la imagen en GHCR y crea el release en GitHub |

La imagen se publica con tres tags: la version (`1.0.0`), la version corta (`1.0`) y `latest`. Lleva el modelo que esta en DVC, con su version del Model Registry (label `model.version`), y su propia version en `APP_VERSION` (el release la pasa como `--build-arg`), que `/health` muestra como `app_version`.

```bash
git tag v1.0.0
git push origin v1.0.0
```

```bash
docker pull ghcr.io/javi2481/customer-churn-ml-j-a:1.0.0
```

Releases publicados: [v1.0.0](https://github.com/javi2481/customer-churn-ml-j-a/releases/tag/v1.0.0) (commit `5a3514f`) , [v1.0.1](https://github.com/javi2481/customer-churn-ml-j-a/releases/tag/v1.0.1) (suma la pagina de inicio, la version fija en el compose y `restart`) y [v1.0.2](https://github.com/javi2481/customer-churn-ml-j-a/releases/tag/v1.0.2) (version de la app en `/health`, Prometheus y Grafana en el host, pagina de inicio con el estado y el monitoreo) y [v1.0.3](https://github.com/javi2481/customer-churn-ml-j-a/releases/tag/v1.0.3) (las cards de la pagina de inicio abren en una pestana nueva), los cuatro con el modelo `churn-classifier` v1.

Los dos workflows necesitan el secret `DAGSHUB_TOKEN` (Settings -> Secrets and variables -> Actions) para hacer `dvc pull`.

## Deploy en Linux (AWS Lightsail)

El servicio corre en un host Linux distinto del de desarrollo, con Docker Engine y Docker Compose, y baja la imagen publicada en GHCR:

```text
git push -> GitHub Actions -> pytest -> docker build -> GHCR -> docker compose pull -> Linux -> docker compose up -d
```

| | |
|---|---|
| **URLs** | API y pagina de inicio: http://100.57.144.255:8000 · Grafana: http://100.57.144.255:3000 · Prometheus: http://100.57.144.255:9090 (IP fija) |
| **Host** | AWS Lightsail `churn-api`, `us-east-1a`: Ubuntu 24.04, x86_64, 2 vCPU, 1 GB de RAM + 2 GB de swap |
| **Software** | Docker Engine 29.10.1 y Docker Compose v5.8.1 (repositorio oficial de Docker) |
| **Firewall** | `8000`, `3000` y `9090` abiertos; `22` (SSH) solo desde la IP de quien opera |
| **Que corre** | todo el stack: la API (`compose.yaml`) y Prometheus + Grafana (`compose.monitoring.yaml`). Grafana se ve sin login en solo lectura; para editar hace falta la contrasena de admin del `.env` del host |

Lo que se verifico en el host (08/12/2026):

- `/health` y `/predict` desde otra red: `200`, con el `request_id` en el JSON y en el header `X-Request-ID`.
- Ese `request_id` aparece en `docker compose logs api` con la prediccion, la version del modelo y `duration_ms`.
- Despues de reiniciar el host, la API volvio a levantarse sola y quedo `(healthy)` (por `restart: unless-stopped`).

### Preparar el host (una vez)

1. Crear la instancia (Ubuntu 24.04, x86_64) con una IP fija y abrir los puertos `8000`, `3000` y `9090` (a todos) y `22` (solo la IP propia).
2. Instalar Docker Engine y el plugin de Compose con el [repositorio oficial de Docker para Ubuntu](https://docs.docker.com/engine/install/ubuntu/) y sumar el usuario al grupo `docker`.
3. Con 1 GB de RAM, agregar swap (2 GB en `/swapfile`, persistente en `/etc/fstab`).

### Deploy y actualizacion

```bash
git clone https://github.com/javi2481/customer-churn-ml-j-a.git && cd customer-churn-ml-j-a
# .env (no va a Git): la version, los dos compose y la contrasena de admin de Grafana
cat > .env <<EOF
IMAGE_TAG=1.0.3
COMPOSE_FILE=compose.yaml:compose.monitoring.yaml
GRAFANA_ADMIN_PASSWORD=<una-contrasena-propia>
EOF
docker compose pull && docker compose up -d
docker compose ps                         # api (healthy), prometheus y grafana Up
```

Con `COMPOSE_FILE` en el `.env`, `docker compose` (sin `-f`) maneja los tres servicios juntos: los comandos del RUNBOOK son los mismos que en local. En Linux los archivos se separan con `:` (en Windows, con `;`).

Para actualizar se cambia solo la linea de la version (`sed -i 's/^IMAGE_TAG=.*/IMAGE_TAG=X.Y.Z/' .env`; con `echo ... > .env` se borrarian `COMPOSE_FILE` y la contrasena) y se repite `pull` + `up -d`. El resto de la operacion (logs, detener, volver atras) esta en el [RUNBOOK](RUNBOOK.md).

**Costo:** Lightsail cobra por hora aunque la instancia este apagada; al terminar la evaluacion se borran la instancia y la IP fija.

## Observabilidad (entrega final)

Para saber si la API anda bien en produccion y si los clientes que llegan se siguen pareciendo a los del entrenamiento.

En que nos basamos:

- **Consigna de la entrega final** (Logging y operacion + Data Drift): logs con `request_id`, latencia y version del modelo, y un reporte de drift con Evidently con su analisis. Esto es lo obligatorio.
- **Clase 14** (Monitoreo y observabilidad): que medir en un servicio de ML y por que drift no es lo mismo que que el modelo empeoro.
- **Clase 15** (Prometheus, Grafana y Evidently): el lab con `/metrics` usando `prometheus_client`, Prometheus, Grafana, la alerta de p95 > 0,5 s y el reporte de Evidently 0.6.7 con `DataDriftPreset` y `DataQualityPreset`. Prometheus y Grafana no los pide la consigna: los sumamos porque son parte de la cursada.

Lo armamos aparte para no tocar lo de la entrega 2: todo lo de la API esta en `app/observability.py` y Prometheus/Grafana en `compose.monitoring.yaml`. `docker compose up --build` sigue levantando solo la API, como antes.

| Que | Donde | Que hace |
|---|---|---|
| Logs | `app/observability.py` | Cada request tiene un `request_id` (tambien vuelve en el header `X-Request-ID`) y se loguea con su duracion. Cada prediccion se loguea con su resultado y la version del modelo. |
| Metricas | `GET /metrics` | Predicciones por clase, latencia de `/predict`, requests por endpoint y status, requests en curso, distribucion de la probabilidad y version del modelo cargado. |
| Prometheus | http://localhost:9090 | Lee `/metrics` cada 5 segundos y evalua las alertas de `monitoring/prometheus/alerts.yml`. |
| Grafana | http://localhost:3000 | Dashboard "Churn API - Monitoreo", ya cargado desde el repo. |
| Drift | `monitoring/drift_report.py` | Reporte de Evidently: datos de entrenamiento contra el lote de produccion. |
| Analisis | `monitoring/ANALISIS_DRIFT.md` | Que cambio, cuanto, que impacto tiene en el modelo y que hariamos. |

### Logs

Un `/predict` deja dos lineas con el mismo `request_id`:

```text
INFO request_id=1665e588-... prediction=NO_CHURN probability=0.12 model_version=1 app_version=1.0.3
INFO request_id=1665e588-... method=POST path=/predict status=200 duration_ms=12.3
```

```bash
docker compose logs api
```

Ademas, si esta definida `REQUEST_LOG_PATH`, cada `/predict` agrega una linea a un archivo JSONL con las 19 features, el resultado, el `request_id` y la fecha (nunca el `customerID`). Por defecto esta apagado; `compose.monitoring.yaml` lo prende y lo deja en `logs/requests.jsonl`. Si el archivo no se puede escribir, la prediccion sale igual y queda un error en el log. Sirve para comparar en el drift lo que llega de verdad a la API contra el historico:

```python
import pandas as pd
actual = pd.read_json("logs/requests.jsonl", lines=True)
```

### Prometheus y Grafana

```bash
docker compose -f compose.yaml -f compose.monitoring.yaml up
```

- Prometheus: http://localhost:9090 (en *Status → Target health* el `ml-api` tiene que estar `UP`)
- Grafana: http://localhost:3000 (abre directo el dashboard; para editar, usuario `admin` y la contrasena de `GRAFANA_ADMIN_PASSWORD`, que en local, sin `.env`, es `admin`)

Alertas (`monitoring/prometheus/alerts.yml`):

| Alerta | Cuando salta |
|---|---|
| `ApiDown` | Prometheus no puede leer la API durante 1 minuto |
| `HighPredictionLatency` | el p95 de `/predict` pasa 0,5 s durante 1 minuto (la de la clase 15) |
| `HighErrorRate` | hay errores 5xx durante 1 minuto |
| `ManyInvalidRequests` | llegan muchos `422` a `/predict` durante 2 minutos |

Los tiempos son cortos para poder mostrarlas en el video; en un servicio real se usarian ventanas mas largas.

### Como detectamos fallas

Lo que pide la consigna: servicio caido, errores HTTP y aumento de latencia. Cada uno se ve con Prometheus/Grafana y tambien sin ellos, con Docker y los logs.

| Que pasa | Con Prometheus y Grafana | Sin ellos (Docker y logs) |
|---|---|---|
| **Servicio caido** | alerta `ApiDown` (Prometheus no puede leer `/metrics` durante 1 minuto); panel "Estado de la API" en 0 | `docker compose ps` muestra `(unhealthy)` o el contenedor no esta; `curl /health` no responde o da `503` |
| **Errores HTTP** | alerta `HighErrorRate` (5xx) y `ManyInvalidRequests` (muchos `422`); panel "Errores por status" | cada request deja `status=...` en el log: `docker compose logs api \| grep "status=5"` |
| **Aumento de latencia** | alerta `HighPredictionLatency` (p95 de `/predict` > 0,5 s); paneles de latencia p50/p95 | cada request deja `duration_ms=...` en el log |

Verificado con trafico conocido (08/12/2026): con 10 predicciones validas y 3 invalidas, Prometheus conto exactamente +10, +10 `200` y +3 `422`, en local y en el host. Las 4 alertas se dispararon al provocarlas: `ManyInvalidRequests` y `ApiDown` en local, `HighPredictionLatency` en el host (con `SIMULATED_DELAY=0.6`).

### Plan de monitoreo

Que se mira, cuando se considera un problema y que se hace (Clase 15: "una alerta sin accion definida es ruido"). Responsable de todo: el equipo (Rodolfo Berrone y Andrea Romeo).

| Que se mira | Como | Umbral | Cada cuanto | Severidad | Que se hace |
|---|---|---|---|---|---|
| Disponibilidad | `up` de Prometheus, healthcheck de Docker | 1 minuto sin respuesta (`ApiDown`) | continuo (cada 5 s) | critica | `docker compose ps` y `logs api`; volver a la version anterior si el problema vino con un release |
| Errores del servicio | `http_requests_total` con status 5xx | cualquier 5xx durante 1 minuto (`HighErrorRate`) | continuo | critica | buscar el `request_id` en los logs; un `503` suele ser falta de modelo |
| Datos invalidos | `http_requests_total` con status 422 en `/predict` | mas de 0,1 por segundo durante 2 minutos (`ManyInvalidRequests`) | continuo | warning | ver en los logs que campos fallan y avisar a quien manda los datos |
| Latencia | p95 de `ml_prediction_latency_seconds` | mas de 0,5 s durante 1 minuto (`HighPredictionLatency`) | continuo | warning | revisar CPU del contenedor y `duration_ms` en los logs |
| Distribucion de los scores | `ml_prediction_probability` en Grafana | se corre mucho respecto de lo habitual (sin alerta: se mira) | al revisar el dashboard | info | correr el drift para ver si cambiaron los clientes |
| Data drift | `monitoring/drift_report.py` (Evidently) | columna con distancia > 0,1; dataset con drift si mas de la mitad de las columnas | por lote nuevo (a mano) | warning | investigar la causa y esperar las etiquetas; no reentrenar solo por drift |
| Calidad del modelo | quality gate del train | recall >= 0,75 y precision > tasa de churn | en cada reentrenamiento | bloqueante | si no pasa, el modelo no se registra y sigue el anterior |

### Generar trafico y experimentos

Con el stack levantado, en otra terminal (con el `.venv` de la API):

```bash
# 200 clientes del historico, 10 % con errores a proposito (dan 422)
python -m scripts.generate_traffic

# clientes de produccion: en Grafana se ve como sube la probabilidad de churn
python -m scripts.generate_traffic --source production --invalid 0
```

Para hacer saltar la alerta de latencia se le agrega una demora artificial a `/predict` con `SIMULATED_DELAY` (por defecto es 0):

```powershell
$env:SIMULATED_DELAY="0.6"; docker compose -f compose.yaml -f compose.monitoring.yaml up -d api
python -m scripts.generate_traffic --n 180 --pause 0 --invalid 0
```

Pasado un minuto, `HighPredictionLatency` queda en `FIRING` (Prometheus → *Alerts*). Para volver a la normalidad: `$env:SIMULATED_DELAY="0"` y repetir el `up -d api`.

### Scoring por lote

Para predecir muchos clientes sin levantar la API (por ejemplo, la lista del mes para el equipo de retencion). Usa el mismo modelo y umbral que la API:

```bash
python -m scripts.score_batch
```

Lee `data/scoring/scoring_batch.csv` (100 clientes, viene con `dvc pull`) y deja `reports/scoring/predicciones.csv` con `customerID`, `prediction`, `probability`, `risk_level` y `model_version`. Con `--input` y `--output` se usa otro archivo. Si al CSV le falta una columna, corta con error y no escribe nada.

### Data Drift con Evidently

El lote de produccion (`data/production/customer_churn_current.csv`) esta versionado con DVC, igual que el historico: se baja con `dvc pull`.

Evidently 0.6.7 necesita una version de numpy mas vieja que la que usa la API, asi que va en un entorno aparte (`.venv-monitoring`) para no romper la API. Tampoco entra en la imagen de Docker.

```bash
python -m venv .venv-monitoring
.venv-monitoring\Scripts\pip install -r requirements-monitoring.txt
.venv-monitoring\Scripts\python -m monitoring.drift_report
```

Deja `reports/drift_report.html` (se abre en el navegador) y `reports/drift_summary.json`.

Como cambian las predicciones del modelo (con el `.venv` de la API):

```bash
python -m monitoring.prediction_drift
```

En resumen: hay drift en 11 de 19 columnas (clientes mas nuevos, mes a mes, con fibra y que pagan mas) y el modelo (v1, umbral 0,226) pasa de predecir 44,2 % de churn a 73,8 % (con el 0,5 de antes era 18,6 % a 45,6 %). Como el lote de produccion no trae `Churn`, no sabemos si el modelo acierta: la propuesta es investigar la causa y esperar las etiquetas antes de reentrenar. El detalle esta en [monitoring/ANALISIS_DRIFT.md](monitoring/ANALISIS_DRIFT.md).

### Diferencias con el lab de la clase 15

- En la clase Evidently corria como un servicio mas del compose (puerto 8001). Aca es un script que genera el reporte, porque el drift se mira por lote y no hace falta tenerlo prendido. Ademas asi no se mezcla con las dependencias de la API.
- Sumamos metricas al lab: latencia por endpoint, requests en curso, distribucion de la probabilidad y version del modelo.
- La latencia de `/predict` solo cuenta las predicciones que salieron bien: un `422` tarda casi nada y bajaria el p95.

## Limitaciones conocidas

- **No sabemos si el modelo acierta en produccion.** Los lotes nuevos no traen `Churn`: el drift muestra que los clientes cambiaron (11 de 19 columnas), pero no si el modelo empeoro. Hace falta esperar las etiquetas reales.
- **Umbral bajo a proposito.** Con 0,226 el modelo encuentra 77 % de los que se van, pero de cada 100 que marca como `CHURN` solo unos 47 se van de verdad. Sirve si llamar de mas es barato.
- **Recall cerca del minimo.** En test da 0,769 contra un minimo de 0,75: con datos nuevos puede quedar abajo.
- **El drift se corre a mano.** No hay un proceso que lo dispare solo ni que lea `logs/requests.jsonl` automaticamente.
- **Reentrenar es manual** (train, `dvc push`, PR) y el alias `champion` se promueve a mano.
- **Sin autenticacion en la API.** Es una decision consciente: es un servicio academico. Si se expusiera a internet, tendria que llevarla.
- **Alertas con ventanas cortas** (1 a 2 minutos) para poder mostrarlas en el video; en un servicio real serian mas largas.
- **Prometheus sin login en el host.** Su interfaz es de solo lectura, pero cualquiera que tenga la URL ve las metricas. Lo dejamos publico para la evaluacion; en un servicio real iria detras de un login o solo en la red interna.
- **Las metricas viven en memoria.** Si se reinicia la API, los contadores (por ejemplo, predicciones totales) vuelven a 0. Prometheus lo entiende, pero el panel de totales arranca de nuevo.
- **La imagen corre como `root`.** Pasarla a un usuario sin privilegios choca con la carpeta `logs/` que se monta desde el host (el JSONL de requests no se podria escribir); queda como mejora.

## Estado actual

Hecho:

- EDA y comparacion de modelos en notebooks; entrenamiento reproducible desde consola, separado en modulos.
- Dataset y modelo versionados con DVC en DagsHub; experimentos y Model Registry en MLflow (DagsHub).
- Trazabilidad: umbral por validacion cruzada, quality gate, tags y alias en el Registry y `model_metadata.json`, que `/health` muestra.
- API `/health` y `/predict` (FastAPI) en Docker Compose con healthcheck; scoring por lote con el mismo modelo.
- Tests con pytest para cada capa (datos, features, entrenamiento, umbral, inferencia, API, scripts y monitoreo).
- Logs con `request_id`, log JSONL de requests, metricas en `/metrics`, Prometheus con alertas y dashboard de Grafana.
- Reporte de Data Drift con Evidently y su analisis.
- CI con GitHub Actions; releases `v1.0.0` a `v1.0.3` publicados y sus imagenes en GHCR (`1.0.3`, `1.0` y `latest` apuntan a la ultima).
- [RUNBOOK.md](RUNBOOK.md) para operar el servicio, [MODEL_CARD.md](MODEL_CARD.md) con el modelo en una pagina y [GUION_VIDEO.md](GUION_VIDEO.md) tentativo.

- Deploy en un host Linux (AWS Lightsail) con Docker Compose, verificado con el runbook; pagina de inicio en `/` con los diagramas y los links a los endpoints.

Falta:

- Video de la presentacion final.
