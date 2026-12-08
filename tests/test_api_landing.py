"""La pagina de inicio (GET /): explica el proyecto y lleva a los endpoints."""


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


# Esta funcion sirve para comprobar que la landing trae los diagramas de flujo en Mermaid
def test_landing_tiene_diagramas_mermaid(client):
    html = client.get("/").text

    assert html.count('class="mermaid"') >= 3


# Esta funcion sirve para comprobar que la landing no aparece en Swagger (no es parte del contrato de la API)
def test_landing_no_esta_en_swagger(client):
    rutas = client.get("/openapi.json").json()["paths"]

    assert "/" not in rutas
