"""API tests. They need the built index (data/chunks.jsonl + data/emb_e5base.npy); skipped if it is missing."""
import os, sys
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
ROOT = os.path.join(os.path.dirname(__file__), "..")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "data", "emb_e5base.npy")), reason="index not built")

@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import app
    with TestClient(app.app) as c: yield c

def test_health(client):
    r = client.get("/health"); assert r.status_code == 200 and r.json()["chunks"] > 0

def test_search_english(client):
    d = client.get("/search", params={"q": "hyperinflation in Zimbabwe", "k": 3}).json()
    assert len(d["results"]) == 3 and "Zimbabwe" in d["results"][0]["title"]

def test_search_arabic(client):
    d = client.get("/search", params={"q": "سعر الدولار مقابل الجنيه", "k": 3}).json()
    assert d["results"][0]["lang"] == "ar"

def test_cache_hit(client):
    client.get("/search", params={"q": "central bank interest rates"})
    assert client.get("/search", params={"q": "central bank interest rates"}).json()["cached"] is True

def test_validation(client):
    assert client.get("/search", params={"q": "a"}).status_code == 422
    assert client.get("/search", params={"q": "valid query", "mode": "nope"}).status_code == 422
