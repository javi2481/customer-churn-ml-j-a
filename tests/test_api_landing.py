"""La pagina de inicio (GET /): explica el proyecto y lleva a los endpoints y al monitoreo."""

import re


# Esta funcion sirve para comprobar que la raiz devuelve la landing en HTML (antes daba 404)
def test_landing_responde_html(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")


# Esta funcion sirve para comprobar que la landing tiene los links a los endpoints que estan levantados
def test_landing_tiene_links_a_los_endpoints(client):
    html = client.get("/").text

    for endpoint in ('href="/docs"', 'href="/health"', 'href="/metrics"'):
        assert endpoint in html


# Esta funcion sirve para comprobar que hay un acceso directo a probar /predict dentro de Swagger
def test_landing_lleva_directo_a_probar_predict(client):
    html = client.get("/").text

    assert 'href="/docs#/default/predict_predict_post"' in html


# Esta funcion sirve para comprobar que la landing lleva a Grafana y a Prometheus (en el mismo host, otro puerto)
def test_landing_tiene_links_al_monitoreo(client):
    html = client.get("/").text

    assert 'data-puerto="3000"' in html
    assert 'data-puerto="9090"' in html


# Esta funcion sirve para comprobar que la landing trae los diagramas de flujo en Mermaid
def test_landing_tiene_diagramas_mermaid(client):
    html = client.get("/").text

    assert html.count('<pre class="mermaid">') >= 3


# Esta funcion sirve para comprobar que la landing no aparece en Swagger (no es parte del contrato de la API)
def test_landing_no_esta_en_swagger(client):
    rutas = client.get("/openapi.json").json()["paths"]

    assert "/" not in rutas


# Esta funcion sirve para comprobar que cada card abre en una pestana nueva (asi el "atras" de Swagger no saca de la landing)
def test_landing_cards_abren_en_pestana_nueva(client):
    html = client.get("/").text
    cards = re.findall(r'<a class="caja card"[^>]*>', html)

    assert len(cards) == 8
    for card in cards:
        assert 'target="_blank"' in card
        assert 'rel="noopener"' in card
