"""compose.yaml usa una version fija de la imagen (consigna, Entrega Final: no depender solo de latest)."""

from pathlib import Path

COMPOSE = Path(__file__).resolve().parents[1] / "compose.yaml"


# Esta funcion sirve para comprobar que el compose no despliega la imagen con latest
def test_compose_no_usa_latest():
    texto = COMPOSE.read_text(encoding="utf-8")
    assert "customer-churn-ml-j-a:latest" not in texto


# Esta funcion sirve para comprobar que la API vuelve sola si se reinicia el host
def test_compose_api_se_reinicia_sola():
    texto = COMPOSE.read_text(encoding="utf-8")
    assert "restart: unless-stopped" in texto


# Esta funcion sirve para comprobar que la version se puede cambiar con IMAGE_TAG y tiene un valor por defecto
def test_compose_version_por_imagen_tag():
    texto = COMPOSE.read_text(encoding="utf-8")
    assert "customer-churn-ml-j-a:${IMAGE_TAG:-" in texto


MONITORING = Path(__file__).resolve().parents[1] / "compose.monitoring.yaml"


# Esta funcion sirve para comprobar que la contrasena de admin de Grafana sale del .env y no esta fija
def test_grafana_password_por_env():
    texto = MONITORING.read_text(encoding="utf-8")
    assert "GF_SECURITY_ADMIN_PASSWORD=${GRAFANA_ADMIN_PASSWORD" in texto


# Esta funcion sirve para comprobar que Prometheus y Grafana tambien vuelven solos si se reinicia el host
def test_monitoreo_se_reinicia_solo():
    texto = MONITORING.read_text(encoding="utf-8")
    assert texto.count("restart: unless-stopped") == 2
