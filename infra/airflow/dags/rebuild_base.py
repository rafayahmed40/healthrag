"""
Airflow DAG: daily base index rebuild with atomic version swap.

Schedule: 2 AM UTC daily

Steps:
  1. snapshot_chunks    — count unembedded chunks, log stats
  2. embed_new_chunks   — embed any chunks where embedded_at IS NULL
  3. build_new_index    — create pubmed_base_v{N+1} from all chunks
  4. run_eval           — measure recall@5 on the new index
  5. eval_gate          — abort if recall@5 drops > 1.5 points vs previous
  6. atomic_swap        — update active_base_version in Postgres
  7. clear_delta        — delete delta entries older than the swap timestamp
  8. schedule_drop_old  — mark old collection for deletion after 24h grace
"""
import logging
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

logger = logging.getLogger(__name__)

DEFAULT_ARGS = {
    "owner": "healthrag",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": False,
}


def _pg_conn():
    import psycopg2
    import os

    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "postgres"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB", "healthrag"),
        user=os.getenv("POSTGRES_USER", "healthrag"),
        password=os.getenv("POSTGRES_PASSWORD", "healthrag"),
    )


def _qdrant_client():
    from qdrant_client import QdrantClient
    import os

    return QdrantClient(
        host=os.getenv("QDRANT_HOST", "qdrant"),
        port=int(os.getenv("QDRANT_PORT", "6333")),
    )


def snapshot_chunks(**ctx):
    conn = _pg_conn()
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM chunks")
        total = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM chunks WHERE embedded_at IS NULL")
        unembedded = cur.fetchone()[0]
        cur.execute("SELECT collection_name FROM active_base_version WHERE id = 1")
        current = cur.fetchone()[0]
    conn.close()

    logger.info("Chunks: total=%d unembedded=%d current_base=%s", total, unembedded, current)
    ctx["ti"].xcom_push("current_collection", current)
    ctx["ti"].xcom_push("total_chunks", total)

    # Derive next version name
    import re
    match = re.search(r"_v(\d+)$", current)
    version = int(match.group(1)) + 1 if match else 2
    next_collection = f"pubmed_base_v{version}"
    ctx["ti"].xcom_push("next_collection", next_collection)
    logger.info("Next collection will be: %s", next_collection)


def embed_new_chunks(**ctx):
    """Embed any chunks not yet in the base index."""
    import sys
    import os

    sys.path.insert(0, "/opt/airflow")
    from index.qdrant_writer import index_all

    next_collection = ctx["ti"].xcom_pull("next_collection", task_ids="snapshot_chunks")
    # We index into the existing base for now; new collection built in next step
    count = index_all(collection="pubmed_base_v1", batch_size=256)
    logger.info("Embedded %d new chunks", count)


def build_new_index(**ctx):
    """Create pubmed_base_v{N+1} and bulk-index all chunks."""
    import sys
    import os

    sys.path.insert(0, "/opt/airflow")
    from qdrant_client.models import Distance, HnswConfigDiff, VectorParams

    next_collection = ctx["ti"].xcom_pull("next_collection", task_ids="snapshot_chunks")
    qdrant = _qdrant_client()

    existing = {c.name for c in qdrant.get_collections().collections}
    if next_collection not in existing:
        qdrant.create_collection(
            collection_name=next_collection,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE),
            hnsw_config=HnswConfigDiff(m=32, ef_construct=256),
        )
        logger.info("Created collection: %s", next_collection)

    from index.qdrant_writer import index_all

    count = index_all(collection=next_collection, batch_size=512)
    logger.info("Built %s with %d chunks", next_collection, count)


def run_eval_on_new(**ctx):
    """Run eval runner against the new index and push recall@5 to XCom."""
    import sys

    sys.path.insert(0, "/opt/airflow")
    from eval.runner import run_eval

    next_collection = ctx["ti"].xcom_pull("next_collection", task_ids="snapshot_chunks")
    results = run_eval(index_version=next_collection, top_k=10)
    recall_5 = results.get("recall_at_5", 0.0)
    ctx["ti"].xcom_push("new_recall_5", recall_5)
    logger.info("New index recall@5 = %.4f", recall_5)


def eval_gate(**ctx):
    """Block the swap if recall@5 dropped > 1.5 points vs previous run."""
    conn = _pg_conn()
    with conn.cursor() as cur:
        current_collection = ctx["ti"].xcom_pull("current_collection", task_ids="snapshot_chunks")
        cur.execute(
            """
            SELECT recall_at_5 FROM eval_runs
            WHERE index_version = %s
            ORDER BY run_timestamp DESC LIMIT 1
            """,
            (current_collection,),
        )
        row = cur.fetchone()
    conn.close()

    prev_recall_5 = row[0] if row else None
    new_recall_5 = ctx["ti"].xcom_pull("new_recall_5", task_ids="run_eval_on_new")

    if prev_recall_5 is not None:
        drop = prev_recall_5 - new_recall_5
        logger.info("recall@5 delta: %.4f → %.4f (drop=%.4f)", prev_recall_5, new_recall_5, drop)
        if drop > 0.015:
            raise ValueError(
                f"Eval gate FAILED: recall@5 dropped {drop:.4f} points "
                f"({prev_recall_5:.4f} → {new_recall_5:.4f}). Blocking index swap."
            )
        logger.info("Eval gate PASSED")
    else:
        logger.info("No previous eval run found — skipping gate check")


def atomic_swap(**ctx):
    """Update active_base_version to point at the new collection."""
    next_collection = ctx["ti"].xcom_pull("next_collection", task_ids="snapshot_chunks")
    conn = _pg_conn()
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE active_base_version SET collection_name = %s, switched_at = NOW() WHERE id = 1",
            (next_collection,),
        )
    conn.commit()
    conn.close()
    logger.info("Atomic swap complete: active base is now %s", next_collection)


def clear_delta(**ctx):
    """Remove delta entries that were committed before the swap timestamp."""
    from qdrant_client.models import Filter, FieldCondition, Range

    conn = _pg_conn()
    with conn.cursor() as cur:
        cur.execute("SELECT switched_at FROM active_base_version WHERE id = 1")
        switched_at = cur.fetchone()[0]
    conn.close()

    qdrant = _qdrant_client()
    import os

    delta_collection = os.getenv("QDRANT_DELTA_COLLECTION", "pubmed_delta")
    try:
        qdrant.delete(
            collection_name=delta_collection,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="embedded_at",
                        range=Range(lte=switched_at.timestamp()),
                    )
                ]
            ),
        )
        logger.info("Cleared delta entries before %s", switched_at)
    except Exception as e:
        logger.warning("Delta clear failed (non-fatal): %s", e)


def schedule_drop_old(**ctx):
    """Log old collection name so a separate cleanup job can drop it after 24h."""
    current_collection = ctx["ti"].xcom_pull("current_collection", task_ids="snapshot_chunks")
    logger.info(
        "Old collection %s can be dropped after 24h grace period. "
        "Run: qdrant.delete_collection('%s')",
        current_collection,
        current_collection,
    )
    # In production: publish to a cleanup queue or schedule a delayed task


with DAG(
    dag_id="rebuild_base_index",
    default_args=DEFAULT_ARGS,
    schedule_interval="0 2 * * *",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["healthrag", "indexing"],
) as dag:

    t_snapshot = PythonOperator(task_id="snapshot_chunks", python_callable=snapshot_chunks)
    t_embed = PythonOperator(task_id="embed_new_chunks", python_callable=embed_new_chunks)
    t_build = PythonOperator(task_id="build_new_index", python_callable=build_new_index)
    t_eval = PythonOperator(task_id="run_eval_on_new", python_callable=run_eval_on_new)
    t_gate = PythonOperator(task_id="eval_gate", python_callable=eval_gate)
    t_swap = PythonOperator(task_id="atomic_swap", python_callable=atomic_swap)
    t_clear = PythonOperator(task_id="clear_delta", python_callable=clear_delta)
    t_drop = PythonOperator(task_id="schedule_drop_old", python_callable=schedule_drop_old)

    t_snapshot >> t_embed >> t_build >> t_eval >> t_gate >> t_swap >> t_clear >> t_drop
