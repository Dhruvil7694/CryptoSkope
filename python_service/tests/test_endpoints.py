# python_service/tests/test_endpoints.py
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock


@pytest.fixture
def client():
    from main import app
    return TestClient(app)


def test_predict_model_not_ready(client):
    with patch("main.predict_price", side_effect=FileNotFoundError("no model")):
        resp = client.post("/predict", json={"symbol": "BTC"})
    assert resp.status_code == 503
    body = resp.json()
    assert body["code"] == "MODEL_NOT_READY"


def test_predict_unknown_symbol(client):
    resp = client.post("/predict", json={"symbol": "FAKECOIN999"})
    # Unknown symbol not in SYMBOL_TO_ID
    assert resp.status_code == 404
    assert resp.json()["code"] == "SYMBOL_NOT_FOUND"


def test_predict_returns_three_horizons(client):
    mock_result = {
        "1h":  {"p10": 42000, "p50": 43000, "p90": 44000, "direction": "up", "direction_confidence": 0.6, "confidence": 0.7, "regime_familiarity": 0.8},
        "24h": {"p10": 41000, "p50": 44000, "p90": 47000, "direction": "up", "direction_confidence": 0.55, "confidence": 0.65, "regime_familiarity": 0.75},
        "7d":  {"p10": 38000, "p50": 45000, "p90": 52000, "direction": "up", "direction_confidence": 0.52, "confidence": 0.6, "regime_familiarity": 0.7},
    }
    with patch("main.predict_price", return_value=mock_result):
        with patch("main.get_current_price", return_value=43000.0):
            resp = client.post("/predict", json={"symbol": "BTC"})
    assert resp.status_code == 200
    body = resp.json()
    assert "predictions" in body
    assert "1h" in body["predictions"]
    assert "p10" in body["predictions"]["1h"]
    assert "confidence" in body["predictions"]["1h"]


def test_aggregate_returns_global_stats(client):
    with patch("main.get_aggregate", return_value={"global": {"btc_dominance_pct": 52.3}}):
        resp = client.get("/aggregate")
    assert resp.status_code == 200
    assert "global" in resp.json()
