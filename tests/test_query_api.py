"""Unit tests for the query API — mocks Qdrant and embed service."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.fixture
def mock_env(monkeypatch):
    monkeypatch.setenv("QDRANT_HOST", "localhost")
    monkeypatch.setenv("QDRANT_PORT", "6333")
    monkeypatch.setenv("EMBED_SERVICE_URL", "http://localhost:8001")
    monkeypatch.setenv("POSTGRES_HOST", "localhost")


FAKE_EMBEDDING = [0.1] * 384


def _make_mock_search_result(pmid, chunk_id, score=0.9):
    result = MagicMock()
    result.score = score
    result.id = chunk_id
    result.payload = {
        "pmid": pmid,
        "chunk_id": chunk_id,
        "chunk_idx": 0,
        "mesh_terms": ["Diabetes"],
        "pub_date_year": 2022,
    }
    return result


def test_recall_at_k():
    from eval.runner import recall_at_k

    relevant = {"A", "B", "C"}
    retrieved = ["A", "D", "B", "E", "C"]
    assert recall_at_k(relevant, retrieved, 1) == pytest.approx(1 / 3)
    assert recall_at_k(relevant, retrieved, 5) == pytest.approx(1.0)
    assert recall_at_k(set(), retrieved, 5) == 0.0


def test_mrr():
    from eval.runner import mrr

    relevant = {"B"}
    retrieved = ["A", "B", "C"]
    assert mrr(relevant, retrieved) == pytest.approx(0.5)

    assert mrr({"A"}, ["A", "B"]) == pytest.approx(1.0)
    assert mrr({"Z"}, ["A", "B"]) == pytest.approx(0.0)


def test_ndcg_at_k():
    from eval.runner import ndcg_at_k
    import math

    relevant = {"A", "C"}
    retrieved = ["A", "B", "C", "D"]
    # position 0 (rank 1): A is relevant, gain = 1.0 / log2(2) = 1.0
    # position 2 (rank 3): C is relevant, gain = 1.0 / log2(4) = 0.5
    # ideal: [1, 1, 0, 0] — same positions
    score = ndcg_at_k(relevant, retrieved, k=4)
    assert 0.0 < score <= 1.0


def test_merger_dedup_prefers_delta():
    """Delta results should override base for same chunk_id."""
    import asyncio
    from unittest.mock import AsyncMock
    from query.merger import merged_search

    base_result = {
        "score": 0.95,
        "chunk_id": "chunk-001",
        "pmid": "111",
        "chunk_idx": 0,
        "mesh_terms": [],
        "pub_date_year": 2020,
        "source": "pubmed_base_v1",
    }
    delta_result = {
        "score": 0.92,
        "chunk_id": "chunk-001",
        "pmid": "111",
        "chunk_idx": 0,
        "mesh_terms": [],
        "pub_date_year": 2020,
        "source": "pubmed_delta",
    }

    async def fake_search(client, collection, query_vector, top_k, qdrant_filter):
        if "base" in collection:
            return [base_result]
        return [delta_result]

    async def run():
        with patch("query.merger._search_collection", side_effect=fake_search):
            client = AsyncMock()
            results = await merged_search(client, "pubmed_base_v1", [0.1] * 384, top_k=10)
        return results

    results = asyncio.get_event_loop().run_until_complete(run())
    assert len(results) == 1
    assert results[0]["source"] == "pubmed_delta"
