"""
Two-tier result merger: queries base + delta Qdrant collections in parallel,
merges by score, and deduplicates (delta wins on chunk_id collision).
"""
import asyncio
import logging
from typing import Any

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Filter

from config import settings

logger = logging.getLogger(__name__)


async def _search_collection(
    client: AsyncQdrantClient,
    collection: str,
    query_vector: list[float],
    top_k: int,
    qdrant_filter: Filter | None,
) -> list[dict]:
    try:
        results = await client.search(
            collection_name=collection,
            query_vector=query_vector,
            limit=top_k,
            query_filter=qdrant_filter,
            with_payload=True,
            score_threshold=0.0,
        )
        return [
            {
                "score": r.score,
                "chunk_id": r.payload.get("chunk_id", str(r.id)),
                "pmid": r.payload.get("pmid", ""),
                "chunk_idx": r.payload.get("chunk_idx", 0),
                "mesh_terms": r.payload.get("mesh_terms", []),
                "pub_date_year": r.payload.get("pub_date_year"),
                "source": collection,
            }
            for r in results
        ]
    except Exception as e:
        logger.warning("Search failed on collection %s: %s", collection, e)
        return []


async def merged_search(
    client: AsyncQdrantClient,
    active_base_collection: str,
    query_vector: list[float],
    top_k: int,
    qdrant_filter: Filter | None = None,
) -> list[dict]:
    """Query base + delta in parallel; merge and deduplicate results."""
    base_task = _search_collection(
        client, active_base_collection, query_vector, top_k, qdrant_filter
    )
    delta_task = _search_collection(
        client, settings.qdrant_delta_collection, query_vector, top_k, qdrant_filter
    )

    base_results, delta_results = await asyncio.gather(base_task, delta_task)

    # Deduplicate: delta overrides base for the same chunk_id
    seen: dict[str, dict] = {}
    for r in base_results:
        seen[r["chunk_id"]] = r
    for r in delta_results:
        seen[r["chunk_id"]] = r  # delta wins

    merged = sorted(seen.values(), key=lambda x: x["score"], reverse=True)[:top_k]

    delta_contributed = any(r["source"] == settings.qdrant_delta_collection for r in merged)
    if delta_contributed:
        logger.debug("Delta collection contributed to top-%d results", top_k)

    return merged
