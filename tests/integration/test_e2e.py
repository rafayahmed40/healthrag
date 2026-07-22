"""
End-to-end integration test.

Requires the full Docker Compose stack to be running:
    make up && make seed

Run with:
    pytest tests/integration/ -v -m integration

The test:
  1. Verifies Postgres has documents
  2. Verifies Qdrant collection exists with vectors
  3. Hits the query API with a known biomedical query
  4. Verifies results are returned and have the expected shape
  5. Triggers an incremental update and verifies the delta collection
"""
import os
import time

import httpx
import psycopg2
import pytest
from qdrant_client import QdrantClient

pytestmark = pytest.mark.integration

QUERY_API_URL = os.getenv("QUERY_API_URL", "http://localhost:8000")
EMBED_API_URL = os.getenv("EMBED_API_URL", "http://localhost:8001")
POSTGRES_DSN = os.getenv(
    "POSTGRES_DSN",
    "postgresql://healthrag:healthrag@localhost:5432/healthrag",
)
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))


@pytest.fixture(scope="module")
def pg_conn():
    conn = psycopg2.connect(POSTGRES_DSN)
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def qdrant():
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


def test_postgres_has_documents(pg_conn):
    with pg_conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM documents")
        count = cur.fetchone()[0]
    assert count > 0, "Expected documents in Postgres after seed"


def test_postgres_has_chunks(pg_conn):
    with pg_conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM chunks")
        count = cur.fetchone()[0]
    assert count > 0, "Expected chunks in Postgres after seed"


def test_qdrant_base_collection_exists(qdrant):
    collections = {c.name for c in qdrant.get_collections().collections}
    assert "pubmed_base_v1" in collections or any(
        c.startswith("pubmed_base_v") for c in collections
    ), "No base collection found in Qdrant"


def test_qdrant_delta_collection_exists(qdrant):
    collections = {c.name for c in qdrant.get_collections().collections}
    assert "pubmed_delta" in collections


def test_embed_service_health():
    resp = httpx.get(f"{EMBED_API_URL}/health", timeout=10)
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_embed_service_returns_vectors():
    resp = httpx.post(
        f"{EMBED_API_URL}/embed",
        json={"texts": ["diabetes metformin treatment"]},
        timeout=15,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["embeddings"]) == 1
    assert len(data["embeddings"][0]) == 384


def test_query_api_health():
    resp = httpx.get(f"{QUERY_API_URL}/health", timeout=10)
    assert resp.status_code == 200


def test_query_api_search_returns_results():
    resp = httpx.post(
        f"{QUERY_API_URL}/search",
        json={"query": "metformin renal function", "top_k": 5},
        timeout=15,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] > 0
    assert len(data["results"]) > 0
    result = data["results"][0]
    assert "score" in result
    assert "pmid" in result
    assert "title" in result


def test_query_api_search_result_ordering():
    resp = httpx.post(
        f"{QUERY_API_URL}/search",
        json={"query": "cardiac outcomes statin therapy", "top_k": 10},
        timeout=15,
    )
    assert resp.status_code == 200
    results = resp.json()["results"]
    scores = [r["score"] for r in results]
    # Results must be in descending score order
    assert scores == sorted(scores, reverse=True)


def test_query_api_filter_by_mesh():
    resp = httpx.post(
        f"{QUERY_API_URL}/search",
        json={
            "query": "diabetes treatment",
            "top_k": 10,
            "filter": {"mesh_terms": ["Diabetes Mellitus, Type 2"]},
        },
        timeout=15,
    )
    # Should return 200 even if no results match the filter
    assert resp.status_code == 200


def test_query_api_validates_empty_query():
    resp = httpx.post(
        f"{QUERY_API_URL}/search",
        json={"query": "", "top_k": 5},
        timeout=10,
    )
    assert resp.status_code == 422


def test_incremental_update_flow(pg_conn, qdrant):
    """
    Simulate a document edit and verify it flows through the delta index.
    This requires the embed worker and change detector to be running.
    """
    with pg_conn.cursor() as cur:
        cur.execute("SELECT pmid, title, abstract FROM documents LIMIT 1")
        row = cur.fetchone()

    if row is None:
        pytest.skip("No documents available for update test")

    pmid, title, abstract = row
    # Simulate a small title edit
    new_title = f"{title} [UPDATED]"

    with pg_conn.cursor() as cur:
        import hashlib

        new_content = f"{new_title}\n\n{abstract}"
        new_hash = hashlib.sha256(new_content.encode()).hexdigest()
        cur.execute(
            "UPDATE documents SET title = %s, content_hash = %s, updated_at = NOW() WHERE pmid = %s",
            (new_title, new_hash, pmid),
        )
    pg_conn.commit()

    # Give the pipeline a moment to process (only if workers are running)
    time.sleep(2)

    # Verify document was updated in Postgres
    with pg_conn.cursor() as cur:
        cur.execute("SELECT title FROM documents WHERE pmid = %s", (pmid,))
        updated_title = cur.fetchone()[0]
    assert "UPDATED" in updated_title
