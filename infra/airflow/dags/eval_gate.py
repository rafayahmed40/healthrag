"""
Airflow DAG: standalone eval gate — runs after every base index rebuild.

This DAG is triggered by the rebuild_base DAG (or can be run independently).
It:
  1. Runs the full eval suite against the current active index
  2. Compares recall@5 against the previous N runs
  3. Fires a Prometheus gauge for the Grafana quality dashboard
  4. Raises an error (blocking downstream) if recall drops > 1.5 points

The prometheus push is done via pushgateway (if configured); otherwise
metrics are just logged.
"""
import logging
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

logger = logging.getLogger(__name__)

DEFAULT_ARGS = {
    "owner": "healthrag",
    "depends_on_past": False,
    "retries": 0,
    "email_on_failure": False,
}

RECALL_DROP_THRESHOLD = 0.015


def _pg_conn():
    import os
    import psycopg2

    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "postgres"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB", "healthrag"),
        user=os.getenv("POSTGRES_USER", "healthrag"),
        password=os.getenv("POSTGRES_PASSWORD", "healthrag"),
    )


def run_eval_task(**ctx):
    import sys

    sys.path.insert(0, "/opt/airflow")
    from eval.runner import run_eval

    results = run_eval(top_k=10)
    ctx["ti"].xcom_push("eval_results", results)
    logger.info("Eval results: %s", results)
    return results


def check_regression(**ctx):
    results = ctx["ti"].xcom_pull("eval_results", task_ids="run_eval")
    if not results:
        raise ValueError("No eval results from previous task")

    new_recall_5 = results.get("recall_at_5", 0.0)
    index_version = results.get("index_version", "unknown")

    conn = _pg_conn()
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT recall_at_5, index_version, run_timestamp
            FROM eval_runs
            ORDER BY run_timestamp DESC
            LIMIT 5
            """
        )
        history = cur.fetchall()
    conn.close()

    if len(history) < 2:
        logger.info("Not enough history to compare — skipping regression check")
        return

    # Compare against best of last 3 runs (excluding current)
    prev_recalls = [row[0] for row in history[1:4] if row[0] is not None]
    if not prev_recalls:
        return

    best_prev = max(prev_recalls)
    drop = best_prev - new_recall_5

    logger.info(
        "Regression check: new=%.4f best_prev=%.4f drop=%.4f threshold=%.4f",
        new_recall_5, best_prev, drop, RECALL_DROP_THRESHOLD,
    )

    try:
        from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

        registry = CollectorRegistry()
        g = Gauge(
            "healthrag_eval_recall_at_5",
            "Current recall@5 score",
            registry=registry,
        )
        g.set(new_recall_5)
        push_to_gateway("pushgateway:9091", job="eval_gate", registry=registry)
    except Exception as e:
        logger.warning("Prometheus push failed (non-critical): %s", e)

    if drop > RECALL_DROP_THRESHOLD:
        conn = _pg_conn()
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE eval_runs SET passed_gate = FALSE WHERE index_version = %s",
                (index_version,),
            )
        conn.commit()
        conn.close()
        raise ValueError(
            f"REGRESSION DETECTED: recall@5 dropped {drop:.4f} points "
            f"({best_prev:.4f} → {new_recall_5:.4f}). "
            f"Index version {index_version} blocked."
        )

    logger.info("No regression detected. Eval gate PASSED.")


with DAG(
    dag_id="eval_gate",
    default_args=DEFAULT_ARGS,
    schedule_interval=None,  # triggered by rebuild_base or manually
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["healthrag", "eval"],
) as dag:

    t_eval = PythonOperator(task_id="run_eval", python_callable=run_eval_task)
    t_check = PythonOperator(task_id="check_regression", python_callable=check_regression)

    t_eval >> t_check
