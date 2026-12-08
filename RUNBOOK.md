# Runbook: operar la API de churn

Para quien tiene que levantar, revisar o actualizar el servicio sin conocer el codigo.
Como esta hecho el proyecto se explica en el [README](README.md); aca estan solo las tareas de operacion.

## Antes de empezar

- Docker Engine y Docker Compose instalados (`docker compose version`).
- El repo clonado (hace falta por `compose.yaml` y la carpeta `monitoring/`).
- Si la imagen de GHCR es privada, loguearse una vez con un token de GitHub que tenga permiso `read:packages`:

```bash
echo <TOKEN> | docker login ghcr.io -u <usuario-de-github> --password-stdin
```

La imagen ya trae el modelo adentro: para operar no hace falta Python, DVC ni entrenar.

Version publicada: `1.0.2` (release [v1.0.2](https://github.com/javi2481/customer-churn-ml-j-a/releases/tag/v1.0.2), modelo `churn-classifier` v1).

`compose.yaml` usa esa version fija, no `latest`. Para correr otra se pone `IMAGE_TAG` en el archivo `.env` al lado del compose (no va a Git).
**Cuidado:** en el host el `.env` tambien tiene `COMPOSE_FILE` y la contrasena de Grafana. Se cambia solo la linea de la version con `sed`; nunca con `echo ... > .env`, que reescribe el archivo y borra el resto:

```bash
sed -i 's/^IMAGE_TAG=.*/IMAGE_TAG=1.0.2/' .env
docker compose config | grep image   # muestra que imagen va a usar
```

## Las 5 tareas basicas

| Tarea | Comando | Que tiene que pasar |
|---|---|---|
| Levantar | `docker compose up -d` | Baja la imagen de GHCR (si no esta) y arranca la API en el puerto 8000 |
| Estado | `docker compose ps` | En `STATUS` aparece `(healthy)` a los ~10 segundos |
| Logs | `docker compose logs api` | Una linea `startup ok model_version=... app_version=...` y despues una por request |
| Detener | `docker compose down` | Se apaga el contenedor y queda apagado (no vuelve solo) |
| Actualizar | cambiar la version en `.env` (`sed -i 's/^IMAGE_TAG=.*/IMAGE_TAG=X.Y.Z/' .env`) y `docker compose pull && docker compose up -d` | Baja la imagen nueva y reemplaza el contenedor |

## Revisar que anda

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @examples/predict_request_valid.json
```

- `/health` devuelve `"status": "ok"`, la version de la imagen que corre (`app_version`) y de donde sale el modelo: `model_version`, `run_id`, `git_commit`, `dataset_md5` y `threshold`.
- `/predict` devuelve `prediction`, `probability`, `risk_level`, `model_version` y `request_id`. El mismo id viene en el header `X-Request-ID`.
- Con ese `request_id` se busca el request en los logs:

```bash
docker compose logs api | grep <X-Request-ID>
```

Aparecen dos lineas: la prediccion (con la version del modelo) y el request (status y `duration_ms`).

## Configuracion

Se pasa por variables de entorno en el compose; ninguna es obligatoria.

| Variable | Para que | Por defecto |
|---|---|---|
| `REQUEST_LOG_PATH` | guardar cada `/predict` en un JSONL (sin `customerID`) | apagado (`compose.monitoring.yaml` lo deja en `logs/requests.jsonl`) |
| `SIMULATED_DELAY` | demora artificial en `/predict`, solo para probar la alerta de latencia | `0` |
| `MODEL_PATH` | usar otro joblib (la metadata se busca en la misma carpeta) | `models/churn_pipeline.joblib` |

## Monitoreo

En el host ya estan incluidos: con `COMPOSE_FILE` en el `.env`, las 5 tareas de arriba manejan API + Prometheus + Grafana juntos. En local hay que nombrar los dos archivos:

```bash
docker compose -f compose.yaml -f compose.monitoring.yaml up -d
```

- Grafana: `:3000`, que abre directo el dashboard "Churn API - Monitoreo" (sin login, solo lectura). Para editar: usuario `admin` y `GRAFANA_ADMIN_PASSWORD`.
- Prometheus: `:9090`. En *Alerts* se ven `ApiDown`, `HighPredictionLatency`, `HighErrorRate` y `ManyInvalidRequests`.
- El reporte de drift se corre a mano (ver README, "Data Drift con Evidently").

## Si algo falla

| Sintoma | Causa probable | Que hacer |
|---|---|---|
| `/health` da `503` o la API no arranca | falta el modelo o `model_metadata.json` en la imagen | ver `docker compose logs api`; volver a una imagen que funcionaba (abajo) |
| `STATUS` queda `(unhealthy)` | la API no contesta `/health` 3 veces seguidas | `docker compose logs api` y `docker compose restart api` (Docker no la reinicia solo por estar unhealthy) |
| Se reinicio el host | mantenimiento o corte | nada: con `restart: unless-stopped` la API vuelve sola; confirmar con `docker compose ps` |
| En los logs aparece `no se pudo escribir REQUEST_LOG_PATH` | la carpeta del JSONL no tiene permiso de escritura o el disco esta lleno | `/predict` sigue respondiendo, pero ese request no queda en el JSONL; revisar permisos y espacio de `logs/` |
| `/predict` da `422` | el JSON esta mal (falta un campo, valor que no existe, monto negativo) | el detalle viene en la respuesta; es un error del que llama, no del servicio |
| `port is already allocated` | otro proceso usa el 8000 | apagar ese proceso o cambiar `"8000:8000"` por `"8080:8000"` en `compose.yaml` |
| `denied` al bajar la imagen | falta `docker login ghcr.io` | ver "Antes de empezar" |

## Volver a una version anterior

Cada release publica la imagen con su version (`1.0.0`, `1.0`) ademas de `latest`.
Se pone en `.env` la version que funcionaba (solo esa linea) y se repite el `up`:

```bash
sed -i 's/^IMAGE_TAG=.*/IMAGE_TAG=1.0.1/' .env
docker compose pull && docker compose up -d
```

## Reentrenar y publicar un modelo nuevo

Esto no lo hace quien opera: es una tarea de desarrollo. Se deja aca para que se vea el recorrido completo.
El reentrenamiento es manual, no automatico, y se hace cuando hay datos nuevos **con** `Churn`. El drift solo no alcanza para reentrenar.

1. **Datos nuevos:** reemplazar `data/raw/customer_churn_historical.csv`, despues `dvc add data/raw/customer_churn_historical.csv` y `dvc push`.
2. **Commitear antes de entrenar:** el `git_commit` que queda en la metadata es el del momento del train.
3. **Entrenar contra DagsHub:** con las variables del README (`MLFLOW_TRACKING_URI`, usuario, token y `PYTHONUTF8=1` en Windows), correr `python -m src.training.train`.
   - Si no pasa el quality gate (recall >= 0,75 y precision mayor que la tasa de churn), termina con error y no deja nada. El modelo en uso no cambia.
   - Si pasa, deja una version nueva en el Registry con alias `candidate` y la escribe en `models/`.
4. **Comparar:** en MLflow, la version `candidate` contra la `champion` (recall y precision con su umbral).
5. **Promover:** si la nueva es mejor, se le pasa el alias `champion`:

```python
from mlflow import MlflowClient

# con MLFLOW_TRACKING_URI, usuario y token de DagsHub definidos
MlflowClient().set_registered_model_alias("churn-classifier", "champion", "2")  # "2" = version nueva
```

   Si no es mejor, recuperar el modelo anterior con `git checkout models.dvc` y `dvc checkout models`.

6. **Publicar:** `dvc add models`, `dvc push`, y un PR con `models.dvc` (el joblib y la metadata viajan por DVC, no por Git). El CI corre los tests con el modelo nuevo.
7. **Release:** despues del merge, `git tag vX.Y.Z` y `git push origin vX.Y.Z`. El workflow publica la imagen en GHCR y quien opera hace "Actualizar". En el mismo PR del release conviene subir la version por defecto de `compose.yaml` (`${IMAGE_TAG:-X.Y.Z}`).

## Donde corre

| | |
|---|---|
| Host | AWS Lightsail `churn-api` (Ubuntu 24.04, x86_64, 1 GB de RAM + 2 GB de swap), IP fija `100.57.144.255` |
| Entrar | `ssh ubuntu@100.57.144.255` (clave del equipo; el puerto 22 solo acepta la IP de quien opera) |
| Carpeta | `~/customer-churn-ml-j-a`, con la version a correr en `.env` |
| Publico | http://100.57.144.255:8000 (pagina de inicio, `/docs`, `/health`, `/metrics`), Grafana en `:3000` y Prometheus en `:9090` |
| `.env` | `IMAGE_TAG`, `COMPOSE_FILE=compose.yaml:compose.monitoring.yaml` (asi `docker compose` levanta API + Prometheus + Grafana) y `GRAFANA_ADMIN_PASSWORD` (propia, nunca `admin`) |

Si cambia la IP de quien opera, el SSH deja de responder: hay que actualizar la regla del puerto 22 en el firewall de Lightsail.
Como se preparo el host (Docker, swap, firewall) esta en el README, "Deploy en Linux".

Verificado en ese host el 08/12/2026: levantar, estado `(healthy)`, `/health` y `/predict` desde otra red, el `request_id` en los logs y que la API vuelve sola despues de reiniciar el host. Antes se habia probado con Docker Desktop (Windows).
