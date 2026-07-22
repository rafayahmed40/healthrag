"""
Kafka consumer: doc.changed → diffed chunk-level events.

For each upsert:
  1. Re-chunk the new content
  2. Diff new chunk hashes against existing hashes in Postgres
  3. Publish changed/new chunks → chunk.embed_needed
  4. Publish removed chunks → chunk.delete_needed

This is the core incremental re-indexing logic. The key metric logged per
document is `chunks_changed_ratio` — expected ~0.05-0.40 for typical edits,
versus 1.0 for a naive full-reindex.

Usage:
    python -m ingest.change_detector
"""
import json
import logging
import signal
import sys

import psycopg2
import psycopg2.extras
from kafka import KafkaConsumer, KafkaProducer
from prometheus_client import Counter, Histogram, start_http_server

from config import settings
from ingest.chunker import chunk_document, chunk_hash

logger = logging.getLogger(__name__)

# ── Metrics ────────────────────────────────────────────────────────────────────
chunks_changed = Counter(
    "healthrag_chunks_changed_total",
    "Total chunks that needed re-embedding",
)
chunks_unchanged = Counter(
    "healthrag_chunks_unchanged_total",
    "Total chunks that were identical and skipped",
)
changed_ratio_hist = Histogram(
    "healthrag_chunks_changed_ratio",
    "Fraction of chunks changed per document update",
    buckets=[0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0],
)
docs_processed = Counter("healthrag_docs_processed_total", "Documents processed by change detector")


def _get_existing_hashes(conn, pmid: str) -> dict[int, tuple[str, str]]:
    """Return {chunk_idx: (chunk_id, chunk_hash)} for existing chunks."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT chunk_idx, chunk_id::text, chunk_hash FROM chunks WHERE pmid = %s",
            (pmid,),
        )
        return {row[0]: (row[1], row[2]) for row in cur.fetchall()}


def _upsert_chunks(conn, chunks: list[dict]) -> None:
    rows = [(c["pmid"], c["chunk_idx"], c["chunk_text"], c["chunk_hash"]) for c in chunks]
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            """
            INSERT INTO chunks (pmid, chunk_idx, chunk_text, chunk_hash)
            VALUES %s
            ON CONFLICT (pmid, chunk_idx) DO UPDATE SET
                chunk_text = EXCLUDED.chunk_text,
                chunk_hash = EXCLUDED.chunk_hash,
                embedded_at = NULL
            """,
            rows,
        )


def _delete_stale_chunks(conn, pmid: str, keep_up_to_idx: int) -> list[str]:
    """Delete chunks with idx >= keep_up_to_idx, return their chunk_ids."""
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM chunks WHERE pmid = %s AND chunk_idx >= %s RETURNING chunk_id::text",
            (pmid, keep_up_to_idx),
        )
        return [row[0] for row in cur.fetchall()]


def _delete_document(conn, pmid: str) -> list[str]:
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM chunks WHERE pmid = %s RETURNING chunk_id::text", (pmid,)
        )
        chunk_ids = [row[0] for row in cur.fetchall()]
        cur.execute("DELETE FROM documents WHERE pmid = %s", (pmid,))
    return chunk_ids


def process_upsert(conn, producer: KafkaProducer, pmid: str, new_content: str) -> None:
    # Re-chunk the new content
    parts = new_content.split("\n\n", 1)
    title = parts[0] if parts else ""
    abstract = parts[1] if len(parts) > 1 else ""
    new_chunks = chunk_document(pmid, title, abstract)

    existing = _get_existing_hashes(conn, pmid)
    total = max(len(new_chunks), len(existing)) or 1
    changed = 0

    chunks_to_embed = []
    for chunk in new_chunks:
        idx = chunk["chunk_idx"]
        existing_entry = existing.get(idx)
        if existing_entry is None or existing_entry[1] != chunk["chunk_hash"]:
            chunks_to_embed.append(chunk)
            changed += 1

    # Persist upserted chunks
    _upsert_chunks(conn, new_chunks)

    # Remove chunks that no longer exist
    deleted_ids = _delete_stale_chunks(conn, pmid, len(new_chunks))
    conn.commit()

    ratio = changed / total
    changed_ratio_hist.observe(ratio)
    chunks_changed.inc(changed)
    chunks_unchanged.inc(len(new_chunks) - changed)
    docs_processed.inc()

    logger.info(
        "pmid=%s chunks_changed=%d/%d ratio=%.2f",
        pmid, changed, len(new_chunks), ratio,
    )

    # Publish embed tasks for changed chunks
    for chunk in chunks_to_embed:
        producer.send(
            settings.kafka_topic_chunk_embed_needed,
            value=json.dumps(
                {
                    "pmid": chunk["pmid"],
                    "chunk_idx": chunk["chunk_idx"],
                    "chunk_text": chunk["chunk_text"],
                    "chunk_hash": chunk["chunk_hash"],
                }
            ).encode(),
        )

    # Publish delete tasks for removed chunks
    for chunk_id in deleted_ids:
        producer.send(
            settings.kafka_topic_chunk_delete_needed,
            value=json.dumps({"chunk_id": chunk_id, "pmid": pmid}).encode(),
        )


def run() -> None:
    start_http_server(9102)

    consumer = KafkaConsumer(
        settings.kafka_topic_doc_changed,
        bootstrap_servers=settings.kafka_bootstrap_servers,
        group_id="change-detector",
        value_deserializer=lambda b: json.loads(b.decode("utf-8")),
        auto_offset_reset="earliest",
        enable_auto_commit=True,
    )

    producer = KafkaProducer(
        bootstrap_servers=settings.kafka_bootstrap_servers,
    )

    conn = psycopg2.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
    )

    def _shutdown(sig, frame):
        logger.info("Shutting down change detector")
        consumer.close()
        conn.close()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    logger.info("Change detector listening on %s", settings.kafka_topic_doc_changed)

    for message in consumer:
        payload = message.value
        pmid = payload.get("pmid")
        op = payload.get("op")

        try:
            if op == "delete":
                chunk_ids = _delete_document(conn, pmid)
                conn.commit()
                for cid in chunk_ids:
                    producer.send(
                        settings.kafka_topic_chunk_delete_needed,
                        value=json.dumps({"chunk_id": cid, "pmid": pmid}).encode(),
                    )
                logger.info("Deleted pmid=%s (%d chunks)", pmid, len(chunk_ids))

            elif op == "upsert" and payload.get("new_content"):
                process_upsert(conn, producer, pmid, payload["new_content"])

        except Exception as e:
            logger.exception("Error processing pmid=%s op=%s: %s", pmid, op, e)
            conn.rollback()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
