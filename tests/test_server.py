import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from serving_hub.server import app

client = TestClient(app)


def test_healthz():
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_encode_endpoint():
    resp = client.post("/v1/encode", json={"texts": ["hello", "world"]})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["embeddings"]) == 2


def test_score_endpoint():
    resp = client.post(
        "/v1/score",
        json={"query": "machine learning", "candidates": ["ML is great", "totally unrelated sentence"]},
    )
    assert resp.status_code == 200
    assert len(resp.json()["scores"]) == 2


def test_extract_endpoint():
    resp = client.post("/v1/extract", json={"text": "Email test@example.com for $100."})
    assert resp.status_code == 200
    assert len(resp.json()["entities"]) >= 1


def test_generate_endpoint_without_key():
    resp = client.post("/v1/generate", json={"prompt": "hello"})
    assert resp.status_code == 200
    assert "template-stub" in resp.json()["usage"]["backend"]


def test_readyz_reflects_resident_models_after_use():
    client.post("/v1/encode", json={"texts": ["warm up the encoder"]})
    resp = client.get("/readyz")
    assert "hashing-encoder-v1" in resp.json()["resident_models"]


def test_models_endpoint_lists_configs():
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    models = resp.json()["models"]
    assert "hashing-encoder-v1" in models
    assert models["hashing-encoder-v1"]["stands_in_for"] == "sentence-transformers/all-MiniLM-L6-v2"
