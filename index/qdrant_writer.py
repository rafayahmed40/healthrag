"""
Bulk embed + upsert all unembedded chunks into Qdrant.

Creates collections if they don't exist:
  - pubmed_base_v1  (HNSW m=32, ef_construct=256) — stable index
  - pubmed_delta    (HNSW m=8,  ef_construct=64)  — hot delta index

Usage:
    python -m index.qdrant_writer --all
    python -m index.qdrant_writer --all --batch-size 512 --collection pubmed_base_v1
"""
import argparse
import logging
import time
import uuid

import psycopg2
import psycopg2.extras
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    HnswConfigDiff,
    PointStruct,
    VectorParams,
)

from config import settings
from embed.embedder import embed_batch

logger = logging.getLogger(__name__)

COLLECTION_CONFIGS = {
    "pubmed_base_v1": HnswConfigDiff(m=32, ef_construct=256),
    "pubmed_delta": HnswConfigDiff(m=8, ef_construct=64),
}


def ensure_collections(qdrant: QdrantClient) -> None:
    existing = {c.name for c in qdrant.get_collections().collections}

    for name, hnsw_config in COLLECTION_CONFIGS.items():
        if name not in existing:
            qdrant.create_collection(
                collection_name=name,
                vectors_config=VectorParams(
                    size=settings.qdrant_vector_dim,
                    distance=Distance.COSINE,
                ),
                hnsw_config=hnsw_config,
            )
            logger.info("Created collection: %s", name)
        else:
            logger.info("Collection already exists: %s", name)


def _iter_unembedded_chunks(conn, collection: str, batch_size: int):
    """Yield batches of chunks that haven't been embedded into the target collection."""
    offset = 0
    while True:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            if collection == settings.qdrant_base_collection:
                cur.execute(
                    """
                    SELECT c.chunk_id, c.pmid, c.chunk_idx, c.chunk_text, c.chunk_hash,
                           d.mesh_terms, d.pub_date
                    FROM chunks c
                    JOIN documents d ON c.pmid = d.pmid
                    WHERE c.embedded_at IS NULL
                    ORDER BY c.pmid, c.chunk_idx
                    LIMIT %s OFFSET %s
                    """,
                    (batch_size, offset),
                )
            else:
                # Delta: any not yet in delta
                cur.execute(
                    """
                    SELECT c.chunk_id, c.pmid, c.chunk_idx, c.chunk_text, c.chunk_hash,
                           d.mesh_terms, d.pub_date
                    FROM chunks c
                    JOIN documents d ON c.pmid = d.pmid
                    WHERE c.embedded_at IS NULL
                    ORDER BY c.pmid, c.chunk_idx
                    LIMIT %s OFFSET %s
                    """,
                    (batch_size, offset),
                )

            rows = cur.fetchall()

        if not rows:
            break

        yield rows
        offset += len(rows)


def _mark_batch_embedded(conn, chunk_ids: list[str]) -> None:
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            "UPDATE chunks SET embedded_at = NOW() WHERE chunk_id = ANY(%s::uuid[])",
            [(chunk_ids,)],
        )
    conn.commit()


def index_all(
    collection: str = "pubmed_base_v1",
    batch_size: int = 256,
) -> int:
    qdrant = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
    ensure_collections(qdrant)

    conn = psycopg2.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
    )

    total = 0
    for rows in _iter_unembedded_chunks(conn, collection, batch_size):
        texts = [r["chunk_text"] for r in rows]
        embeddings = embed_batch(texts, batch_size=min(batch_size, 64))

        points = []
        chunk_ids = []
        for row, vec in zip(rows, embeddings):
            cid = str(row["chunk_id"])
            chunk_ids.append(cid)
            pub_year = row["pub_date"].year if row["pub_date"] else None
            points.append(
                PointStruct(
                    id=cid,
                    vector=vec.tolist(),
                    payload={
                        "pmid": row["pmid"],
                        "chunk_id": cid,
                        "chunk_idx": row["chunk_idx"],
                        "mesh_terms": row["mesh_terms"] or [],
                        "pub_date_year": pub_year,
                    },
                )
            )

        start = time.perf_counter()
        qdrant.upsert(collection_name=collection, points=points)
        elapsed = time.perf_counter() - start

        _mark_batch_embedded(conn, chunk_ids)
        total += len(points)
        logger.info(
            "Upserted %d points to %s (total=%d, upsert_time=%.2fs)",
            len(points), collection, total, elapsed,
        )

    conn.close()
    logger.info("Indexing complete: %d chunks in %s", total, collection)
    return total


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--collection", default="pubmed_base_v1")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    index_all(collection=args.collection, batch_size=args.batch_size)
