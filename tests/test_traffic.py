"""Tests del generador de trafico y de la demora simulada."""

import time

import app.observability as observability
from monitoring.generate_traffic import fila_a_payload, romper_payload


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


# Esta funcion sirve para probar que SIMULATED_DELAY hace mas lento /predict
def test_simulated_delay(client, sample_customer, monkeypatch):
    monkeypatch.setattr(observability, "SIMULATED_DELAY", 0.2)
    inicio = time.perf_counter()
    r = client.post("/predict", json=sample_customer)
    assert r.status_code == 200
    assert time.perf_counter() - inicio >= 0.2

    # /health no se demora
    inicio = time.perf_counter()
    client.get("/health")
    assert time.perf_counter() - inicio < 0.2
