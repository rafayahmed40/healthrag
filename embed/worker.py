"""
Kafka consumer: chunk.embed_needed → embed → upsert to Qdrant delta collection.

Dynamic batching: collects messages for up to 100ms OR 32 chunks, whichever
comes first, then embeds and upserts the batch.

Also handles chunk.delete_needed → delete from delta collection.

Usage:
    python -m embed.worker
"""
import json
import logging
import signal
import sys
import time
from threading import Event

import psycopg2
import psycopg2.extras
from kafka import KafkaConsumer, KafkaProducer
from prometheus_client import Counter, Histogram, start_http_server
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

from config import settings
from embed.embedder import embed_batch

logger = logging.getLogger(__name__)

# ── Metrics ────────────────────────────────────────────────────────────────────
batches_processed = Counter("embed_worker_batches_total", "Embed batches processed")
qdrant_upsert_duration = Histogram(
    "qdrant_upsert_duration_seconds",
    "Time to upsert a batch into Qdrant",
    buckets=[0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
)
deletes_processed = Counter("embed_worker_deletes_total", "Chunks deleted from delta index")

BATCH_MAX_SIZE = 32
BATCH_MAX_WAIT_MS = 100


def _qdrant_client() -> QdrantClient:
    return QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)


def _pg_conn():
    return psycopg2.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
    )


def _get_chunk_id(conn, pmid: str, chunk_idx: int) -> str | None:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT chunk_id::text FROM chunks WHERE pmid = %s AND chunk_idx = %s",
            (pmid, chunk_idx),
        )
        row = cur.fetchone()
    return row[0] if row else None


def _get_doc_metadata(conn, pmid: str) -> dict:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT mesh_terms, pub_date FROM documents WHERE pmid = %s", (pmid,)
        )
        row = cur.fetchone()
    if row is None:
        return {}
    return {
        "mesh_terms": row[0] or [],
        "pub_date_year": row[1].year if row[1] else None,
    }


def _mark_embedded(conn, pmid: str, chunk_idx: int) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE chunks SET embedded_at = NOW() WHERE pmid = %s AND chunk_idx = %s",
            (pmid, chunk_idx),
        )
    conn.commit()


def process_embed_batch(
    qdrant: QdrantClient,
    conn,
    messages: list[dict],
) -> None:
    if not messages:
        return

    texts = [m["chunk_text"] for m in messages]
    embeddings = embed_batch(texts)

    points = []
    for msg, vec in zip(messages, embeddings):
        pmid = msg["pmid"]
        chunk_idx = msg["chunk_idx"]
        chunk_id = _get_chunk_id(conn, pmid, chunk_idx)
        if chunk_id is None:
            logger.warning("chunk_id not found for pmid=%s idx=%d, skipping", pmid, chunk_idx)
            continue

        meta = _get_doc_metadata(conn, pmid)
        points.append(
            PointStruct(
                id=chunk_id,
                vector=vec.tolist(),
                payload={
                    "pmid": pmid,
                    "chunk_id": chunk_id,
                    "chunk_idx": chunk_idx,
                    "mesh_terms": meta.get("mesh_terms", []),
                    "pub_date_year": meta.get("pub_date_year"),
                },
            )
        )

    if not points:
        return

    start = time.perf_counter()
    qdrant.upsert(collection_name=settings.qdrant_delta_collection, points=points)
    qdrant_upsert_duration.observe(time.perf_counter() - start)
    batches_processed.inc()

    for msg in messages:
        _mark_embedded(conn, msg["pmid"], msg["chunk_idx"])

    logger.debug("Upserted %d points to delta collection", len(points))


def run() -> None:
    start_http_server(9103)

    qdrant = _qdrant_client()
    conn = _pg_conn()

    consumer = KafkaConsumer(
        settings.kafka_topic_chunk_embed_needed,
        settings.kafka_topic_chunk_delete_needed,
        bootstrap_servers=settings.kafka_bootstrap_servers,
        group_id="embed-worker",
        value_deserializer=lambda b: json.loads(b.decode("utf-8")),
        auto_offset_reset="earliest",
        enable_auto_commit=False,
        consumer_timeout_ms=BATCH_MAX_WAIT_MS,
    )

    stop_event = Event()

    def _shutdown(sig, frame):
        logger.info("Shutting down embed worker")
        stop_event.set()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    logger.info("Embed worker started")

    pending_embeds: list[dict] = []
    batch_start = time.monotonic()

    def _flush():
        if pending_embeds:
            process_embed_batch(qdrant, conn, pending_embeds)
            pending_embeds.clear()

    while not stop_event.is_set():
        try:
            records = consumer.poll(timeout_ms=BATCH_MAX_WAIT_MS, max_records=BATCH_MAX_SIZE)
        except Exception as e:
            logger.exception("Kafka poll error: %s", e)
            continue

        for tp, msgs in records.items():
            for msg in msgs:
                payload = msg.value
                topic = tp.topic

                if topic == settings.kafka_topic_chunk_delete_needed:
                    chunk_id = payload.get("chunk_id")
                    if chunk_id:
                        try:
                            qdrant.delete(
                                collection_name=settings.qdrant_delta_collection,
                                points_selector=[chunk_id],
                            )
                            deletes_processed.inc()
                        except Exception as e:
                            logger.warning("Delete failed for chunk_id=%s: %s", chunk_id, e)

                elif topic == settings.kafka_topic_chunk_embed_needed:
                    pending_embeds.append(payload)

        elapsed_ms = (time.monotonic() - batch_start) * 1000
        if len(pending_embeds) >= BATCH_MAX_SIZE or elapsed_ms >= BATCH_MAX_WAIT_MS:
            _flush()
            batch_start = time.monotonic()

        consumer.commit()

    _flush()
    consumer.close()
    conn.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
