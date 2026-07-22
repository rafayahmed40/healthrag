"""Unit tests for the embedding module."""
import numpy as np
import pytest


def test_embed_batch_returns_correct_shape():
    from embed.embedder import embed_batch

    texts = ["diabetes treatment outcomes", "metformin renal function"]
    vecs = embed_batch(texts)
    assert vecs.shape == (2, 384)
    assert vecs.dtype == np.float32


def test_embed_batch_single_text():
    from embed.embedder import embed_batch

    vecs = embed_batch(["single text"])
    assert vecs.shape == (1, 384)


def test_embed_batch_empty_returns_empty():
    from embed.embedder import embed_batch

    vecs = embed_batch([])
    assert vecs.shape[0] == 0


def test_embed_batch_normalized():
    """all-MiniLM-L6-v2 with normalize=True should produce unit vectors."""
    from embed.embedder import embed_batch

    vecs = embed_batch(["normalized vector test"])
    norm = np.linalg.norm(vecs[0])
    assert abs(norm - 1.0) < 1e-5


def test_embed_batch_different_texts_different_vectors():
    from embed.embedder import embed_batch

    vecs = embed_batch(["aspirin therapy", "quantum physics"])
    cosine_sim = np.dot(vecs[0], vecs[1])
    assert cosine_sim < 0.99


def test_embed_batch_similar_texts_similar_vectors():
    from embed.embedder import embed_batch

    vecs = embed_batch([
        "metformin for diabetes",
        "metformin treatment in diabetic patients",
    ])
    cosine_sim = np.dot(vecs[0], vecs[1])
    assert cosine_sim > 0.7


def test_embed_batch_custom_batch_size():
    from embed.embedder import embed_batch

    texts = [f"medical abstract {i}" for i in range(100)]
    vecs = embed_batch(texts, batch_size=16)
    assert vecs.shape == (100, 384)


def test_fastapi_embed_endpoint(client):
    resp = client.post("/embed", json={"texts": ["test text"]})
    assert resp.status_code == 200
    data = resp.json()
    assert "embeddings" in data
    assert len(data["embeddings"]) == 1
    assert len(data["embeddings"][0]) == 384


def test_fastapi_embed_endpoint_empty_raises(client):
    resp = client.post("/embed", json={"texts": []})
    assert resp.status_code == 422


def test_fastapi_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from embed.embedder import app

    with TestClient(app) as c:
        yield c
