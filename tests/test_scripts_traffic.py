"""Tests del generador de trafico y de la demora simulada."""

import app.observability as observability
from scripts.generate_traffic import fila_a_payload, romper_payload


# Esta funcion sirve para probar que una fila del CSV se convierte en un JSON valido
def test_fila_a_payload_es_valido(client, df_raw):
    payload = fila_a_payload(df_raw.iloc[0])
    r = client.post("/predict", json=payload)
    assert r.status_code == 200


# Esta funcion sirve para probar que un TotalCharges vacio se manda como null
def test_total_charges_vacio_va_como_null(df_raw):
    fila = df_raw.iloc[0].copy()
    fila["TotalCharges"] = " "
    assert fila_a_payload(fila)["TotalCharges"] is None


# Esta funcion sirve para probar que el payload roto siempre da 422
def test_payload_roto_da_422(client, df_raw):
    payload = fila_a_payload(df_raw.iloc[0])
    for _ in range(10):
        r = client.post("/predict", json=romper_payload(payload))
        assert r.status_code == 422


# Esta clase sirve para reemplazar asyncio en observability: anota cada espera en vez de esperar
class EsperaFalsa:
    def __init__(self):
        self.esperas = []

    async def sleep(self, segundos):
        self.esperas.append(segundos)


# Esta funcion sirve para probar que SIMULATED_DELAY demora /predict y no /health
# (sin medir tiempo real: asi no depende de que tan cargada este la maquina)
def test_simulated_delay(client, sample_customer, monkeypatch):
    espera = EsperaFalsa()
    monkeypatch.setattr(observability, "asyncio", espera)
    monkeypatch.setattr(observability, "SIMULATED_DELAY", 0.2)

    assert client.post("/predict", json=sample_customer).status_code == 200
    assert espera.esperas == [0.2]

    # /health no se demora
    client.get("/health")
    assert espera.esperas == [0.2]


# Esta funcion sirve para probar que con SIMULATED_DELAY en 0 (el valor por defecto) no se espera nada
def test_sin_simulated_delay_no_espera(client, sample_customer, monkeypatch):
    espera = EsperaFalsa()
    monkeypatch.setattr(observability, "asyncio", espera)
    monkeypatch.setattr(observability, "SIMULATED_DELAY", 0)

    assert client.post("/predict", json=sample_customer).status_code == 200
    assert espera.esperas == []
