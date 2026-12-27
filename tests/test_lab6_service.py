from fastapi.testclient import TestClient
from services.api import app, registry
from services.monitor import monitor_app

client = TestClient(app)
monitor_client = TestClient(monitor_app)
VALID = {"features": [0.0] * 279}

def test_contract_valid_predict():
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert len(body["model_sha256"]) == 64

def test_contract_bad_inputs_422():
    cases = [({"features": [0.0] * 278}, "неверная длина"),
             ({"features": ["bad"] * 279}, "неверный тип"),
             ({"features": [1e100] * 279}, "значение за допустимым диапазоном вычислений")]
    for payload, _ in cases:
        response = client.post("/predict", json=payload)
        assert response.status_code == 422, response.text
        assert response.json().get("detail")
    assert client.post("/predict", json={}).status_code == 422

def test_health_metrics_models():
    assert client.get("/health").status_code == 200
    assert client.get("/metrics").status_code == 200
    body = client.get("/models").json()
    assert len(body["versions"]) >= 2
    assert all(len(item["sha256"]) == 64 for item in body["versions"])

def test_promote_and_rollback():
    before = registry.active_version
    candidate = "ae_chunk" if before == "ae_full" else "ae_full"
    promoted = client.post("/promote", json={"version": candidate})
    assert promoted.status_code == 200, promoted.text
    assert promoted.json()["traffic_percent"] == 100.0
    rolled = client.post("/rollback")
    assert rolled.status_code == 200, rolled.text
    assert rolled.json()["active_version"] == before

def test_bad_model_hash_rejected(tmp_path):
    from services.model_registry import ModelRegistry
    import shutil
    import json
    target_dir = tmp_path / "models"
    target_dir.mkdir()
    for name in ["autoencoder_full.pt", "autoencoder_chunk.pt"]:
        shutil.copy2(registry.model_dir / name, target_dir / name)
    manifest = json.loads((registry.model_dir / "model_manifest.json").read_text())
    data = bytearray((target_dir / "autoencoder_full.pt").read_bytes())
    data[-1] ^= 0x01
    (target_dir / "autoencoder_full.pt").write_bytes(data)
    (target_dir / "model_manifest.json").write_text(json.dumps(manifest))
    try:
        ModelRegistry(target_dir, tmp_path / "registry.json")
        assert False, "Повреждённая модель не должна загружаться"
    except ValueError as exc:
        assert "SHA-256" in str(exc)

def test_monitor_service(monkeypatch):
    from services import monitor
    monkeypatch.setattr(monitor, "fetch_service_health", lambda: {"status": "ok", "active_version": "ae_full"})
    monkeypatch.setattr(monitor, "fetch_service_metrics", lambda: {"successful_requests": 1, "error_requests": 0, "lost_requests": 0})
    assert monitor_client.get("/health").status_code == 200
    assert monitor_client.get("/metrics").status_code == 200
    response = monitor_client.get("/dashboard")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"

def test_100_requests_per_address():
    # по 100 запросов к каждому из шести адресов API
    from services import monitor
    monitor.fetch_service_health = lambda: {"status": "ok", "active_version": "ae_full"}
    monitor.fetch_service_metrics = lambda: {"successful_requests": 100, "error_requests": 0, "lost_requests": 0}
    for _ in range(100):
        assert client.get("/health").status_code == 200
    for _ in range(100):
        assert client.post("/predict", json=VALID).status_code == 200
    for _ in range(100):
        assert client.get("/metrics").status_code == 200
    for _ in range(100):
        assert client.get("/models").status_code == 200
    for i in range(100):
        version = "ae_chunk" if i % 2 == 0 else "ae_full"
        assert client.post("/promote", json={"version": version}).status_code == 200
    for _ in range(100):
        assert client.post("/rollback").status_code == 200
    # отдельный мониторинг (по 100 обращений к каждому его адресу)
    for _ in range(100):
        assert monitor_client.get("/health").status_code == 200
    for _ in range(100):
        assert monitor_client.get("/metrics").status_code == 200
    for _ in range(100):
        assert monitor_client.get("/dashboard").status_code == 200

def test_switching_under_concurrent_load():
    from concurrent.futures import ThreadPoolExecutor

    def send_predictions(_):
        return [client.post("/predict", json=VALID).status_code for _ in range(25)]

    def switch_versions(_):
        results = []
        for version in ["ae_chunk", "ae_full"] * 10:
            results.append(client.post("/promote", json={"version": version}).status_code)
            results.append(client.post("/rollback").status_code)
        return results

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(send_predictions, i) for i in range(8)]
        futures.append(pool.submit(switch_versions, 0))
        results = [future.result() for future in futures]
    status_codes = [code for group in results for code in group]
    assert len(status_codes) == 240
    assert all(code == 200 for code in status_codes)
