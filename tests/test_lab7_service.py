from fastapi.testclient import TestClient
from services import api
from services.api import app

client = TestClient(app)
VALID = {"features": [0.0] * 279}

def test_batch_contract():
    response = client.post("/predict/batch", json={"items": [VALID, VALID]})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2
    assert body["n_jobs"] <= 2

def test_batch_rejects_invalid_item():
    response = client.post("/predict/batch", json={"items": [VALID, {"features": [0.0] * 278}]})
    assert response.status_code == 422
    assert response.json()["detail"]

def test_batch_fallback_if_parallel_worker_fails(monkeypatch):
    def fail_parallel(*args, **kwargs):
        raise RuntimeError("simulated worker stop")
    monkeypatch.setattr(api, "Parallel", fail_parallel)
    response = client.post("/predict/batch", json={"items": [VALID, VALID]})
    assert response.status_code == 200, response.text
    assert response.json()["count"] == 2
