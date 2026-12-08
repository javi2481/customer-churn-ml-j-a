# Guion del video final (tentativo)

Para grabar la defensa tecnica: 12 a 15 minutos, con los dos integrantes hablando.
Sigue los bloques de la consigna (seccion 15). Cada bloque dice que mostrar, que decir y cuanto dura.
Quien presenta cada bloque es una propuesta: se puede cambiar, pero los dos tienen que hablar.

## Antes de grabar

- [x] Imagen `v1.0.0` publicada en GHCR.
- [x] El host Linux con la API levantada (`docker compose ps` en `healthy`): AWS Lightsail, http://100.57.144.255:8000.
- [ ] Imagen `v1.0.2` publicada en GHCR. El host corre `1.0.2`: **antes de grabar volverlo a `1.0.1`** (`sed -i 's/^IMAGE_TAG=.*/IMAGE_TAG=1.0.1/' .env`, `docker compose pull`, `docker compose up -d`) para mostrar la actualizacion en vivo en el bloque 8. Nunca `echo ... > .env`: borra la contrasena de Grafana y `COMPOSE_FILE`.
- [ ] Stack de monitoreo arriba en el host (API + Prometheus + Grafana): `docker compose ps` muestra los tres. Grafana en http://100.57.144.255:3000 y Prometheus en http://100.57.144.255:9090.
- [ ] `reports/drift_report.html` generado (`.venv-monitoring\Scripts\python -m monitoring.drift_report`).
- [ ] Pestañas abiertas: repo en GitHub, Actions, paquete en GHCR, DagsHub (MLflow y datos), Swagger, Grafana.
- [ ] **Sin secretos en pantalla:** no abrir `.dvc/config.local`, no mostrar `echo $MLFLOW_TRACKING_PASSWORD`, no mostrar la pagina de tokens ni de secrets de GitHub.
- [ ] Ensayar con cronometro: si se pasa de 15 minutos, recortar el bloque 3 o el 7.

## Bloques

| Tiempo | Bloque | Presenta |
|---|---|---|
| 0:00-1:00 | 1. Contexto y objetivo | Andrea |
| 1:00-2:30 | 2. Datos y pipeline | Andrea |
| 2:30-4:00 | 3. Experimentacion y modelo | Andrea |
| 4:00-5:30 | 4. Trazabilidad | Javier |
| 5:30-7:00 | 5. Servicio y tests | Javier |
| 7:00-8:30 | 6. Docker y Compose | Andrea |
| 8:30-10:00 | 7. CI/CD y GHCR | Javier |
| 10:00-12:00 | 8. Deployment real | Javier |
| 12:00-13:30 | 9. Monitoring y drift | Andrea |
| 13:30-15:00 | 10. Conclusiones | los dos |

### 1. Contexto y objetivo (0:00-1:00)

- **Mostrar:** el README, la seccion "Como funciona" (el diagrama).
- **Decir:** una telco pierde clientes y quiere llamar antes a los que estan por irse. Target `Churn` (Yes/No), clasificacion binaria. Nos importa el recall: un cliente que se va y no avisamos cuesta mas que una llamada de mas. Recorrer el diagrama de izquierda a derecha en una frase por parte.

### 2. Datos y pipeline (1:00-2:30)

- **Mostrar:** DagsHub con el CSV, `data/raw/customer_churn_historical.csv.dvc` (el md5) y `dvc pull` en la terminal.
- **Decir:**
  - El dataset no esta en Git: lo versiona DVC y el `.dvc` guarda su md5.
  - Split 80/20 estratificado con semilla fija.
  - El preprocessing (imputar, one-hot, escalar) esta **adentro** del Pipeline de sklearn, asi train e inferencia hacen exactamente lo mismo.
  - Las columnas estan en un solo lugar (`src/config.py`) y un test controla que coincidan con el schema de la API.

### 3. Experimentacion y modelo (2:30-4:00)

- **Mostrar:** MLflow en DagsHub con los 6 runs y las metricas en columnas.
- **Decir:**
  - El baseline tiene 74 % de accuracy y recall 0: por eso la accuracy no decide.
  - Gana la logistica (mejor recall, F1 y ROC-AUC que el random forest).
  - El umbral no es 0,5: se eligio con validacion cruzada solo en train, apuntando a recall 0,80 por la variacion entre folds.
  - Quality gate en test: recall 0,769 (el minimo es 0,75) y precision 0,469 (mas que la tasa de churn). Si no pasa, no se guarda nada.

### 4. Trazabilidad (4:00-5:30)

- **Mostrar:** `curl http://localhost:8000/health` → en DagsHub el Registry `churn-classifier` v1 (alias `champion`, tags) → el run con ese `run_id` → el commit en GitHub.
- **Decir:** `/health` dice `model_version`, `run_id`, `git_commit`, `dataset_md5` y `threshold`. Con eso se llega:
  - al run en MLflow;
  - a la version del Registry (con los mismos tags);
  - al commit del codigo;
  - a la version exacta del dataset (el md5 es el mismo del `.dvc`).

  Todo sale de `model_metadata.json`, que es la unica fuente.

### 5. Servicio y tests (5:30-7:00)

- **Mostrar:** Swagger (`/docs`), un `/predict` valido (200) y uno con `Contract: "Weekly"` (422), y `pytest` corriendo.
- **Decir:**
  - Pydantic valida antes de llegar al modelo.
  - `risk_level`: LOW por debajo del umbral, MEDIUM hasta 0,70 y HIGH desde ahi. Asi un `CHURN` nunca sale LOW.
  - Los tests estan separados por capa (el prefijo del archivo lo dice) e incluyen el quality gate y que todo el lote de scoring entre en el schema.

### 6. Docker y Compose (7:00-8:30)

- **Mostrar:** el `Dockerfile`, `compose.yaml` (healthcheck), `docker compose up -d` y `docker compose ps` en `(healthy)`.
- **Decir:**
  - La imagen trae el modelo adentro: quien la corre no necesita Python, DVC ni entrenar.
  - El healthcheck le pregunta a `/health`, no solo si el proceso esta prendido.

### 7. CI/CD y GHCR (8:30-10:00)

- **Mostrar:**
  - Una ejecucion real de `ci.yml` en Actions, con los pasos dvc pull, pytest, build y smoke test.
  - La ejecucion de `release.yml` del tag `v1.0.2`.
  - El paquete en GHCR con los tags `1.0.2`, `1.0` y `latest` (y las versiones anteriores).
- **Decir:**
  - Si un test falla, el pipeline corta y no hay imagen.
  - La imagen tiene version explicita, no solo `latest`, y la version del modelo va en un label.

### 8. Deployment real (10:00-12:00)

- **Mostrar:** terminal en el host Linux (`ssh ubuntu@100.57.144.255`) y el navegador.
  - `docker compose ps` con la `1.0.1` en `healthy`. En el navegador, `http://100.57.144.255:8000/health` todavia no dice que version de la aplicacion corre.
  - **Actualizar en vivo:** `sed -i 's/^IMAGE_TAG=.*/IMAGE_TAG=1.0.2/' .env`, `docker compose pull`, `docker compose up -d` y `docker compose ps`.
  - Recargar `/health`: ahora dice `"app_version": "1.0.2"`. Y la pagina de inicio (`/`) muestra ese mismo estado formateado, con los links a Grafana y Prometheus.
  - Desde la PC: `curl` a `/health` y a `/predict` contra la IP, y el `X-Request-ID` de la respuesta.
  - En el host: `docker compose logs api | grep <id>`.
- **Decir:**
  - Es otro host, distinto del de desarrollo (AWS Lightsail, Ubuntu), y se opera con el [RUNBOOK](RUNBOOK.md).
  - La imagen es publica en GHCR: el host no necesita `docker login` ni el codigo fuente, solo el compose y la version en `.env`.
  - Para actualizar es cambiar la version y `pull` + `up -d`; para volver atras, lo mismo con la version anterior.
  - La prediccion queda en el log con su `request_id` y la version del modelo.
  - Si se reinicia el host, la API vuelve sola (`restart: unless-stopped`).

**Esta es la demo obligatoria:** `/predict` real contra el servicio desplegado, con la respuesta y su linea en el log.

### 9. Monitoring y drift (12:00-13:30)

- **Mostrar:** Grafana del host (requests, latencia p95, distribucion de la probabilidad), una alerta en Prometheus del host y `reports/drift_report.html`.
- **Decir:**
  - Drift en 11 de 19 columnas: clientes mas nuevos, mes a mes, con fibra y que pagan mas.
  - El modelo pasa de predecir 44 % de churn a 74 %.
  - **Drift no es lo mismo que el modelo empeoro:** el lote no trae `Churn`, asi que no sabemos si acierta.
  - La accion es investigar y esperar las etiquetas, no reentrenar automatico. El log JSONL de requests deja listos los datos reales para el proximo analisis.

### 10. Conclusiones (13:30-15:00)

- **Mostrar:** `MODEL_CARD.md` (uso previsto, matriz de confusion y limitaciones).
- **Decir:**
  - Limitaciones: sin etiquetas de produccion, umbral bajo a proposito (mas llamadas de mas), recall cerca del minimo, drift y reentreno manuales.
  - En un entorno real cambiariamos:
    - correr el drift programado sobre `logs/requests.jsonl`;
    - alertas con ventanas mas largas;
    - promover el modelo con aprobacion y no a mano.
  - Cerrar respondiendo la pregunta de la consigna (abajo).

## La pregunta que tiene que quedar respondida

> "Si hoy observo una prediccion producida por el sistema, ¿puedo explicar que version de aplicacion y modelo la genero, de donde salio ese modelo y como llego hasta ese servidor?"

Respuesta corta para el cierre:

1. La prediccion trae `model_version` y su `request_id` esta en el log.
2. `/health` da el run, el commit y el md5 del dataset.
3. Ese modelo entro por DVC a la imagen `v1.0.2` que armo el CI (que dice su version en `/health` como `app_version`), y el host la bajo de GHCR.
