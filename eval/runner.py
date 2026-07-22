"""
Eval runner — computes retrieval metrics against the labeled query set.

Metrics:
    recall@1, recall@5, recall@10  — fraction of relevant docs retrieved
    MRR                             — mean reciprocal rank
    nDCG@10                         — normalized discounted cumulative gain

Results are written to Postgres eval_runs table and printed to stdout.

Usage:
    python -m eval.runner
    python -m eval.runner --index-version pubmed_base_v2 --top-k 10
"""
import argparse
import json
import logging
import math
import uuid
from datetime import datetime, timezone

import httpx
import psycopg2
import psycopg2.extras

from config import settings

logger = logging.getLogger(__name__)


def _pg_conn():
    return psycopg2.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
    )


def _load_eval_queries(conn) -> list[dict]:
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute("SELECT query_id, query_text, relevant_pmids FROM eval_queries")
        return [dict(r) for r in cur.fetchall()]


def _run_search(query: str, top_k: int = 10) -> list[str]:
    """Return ordered list of PMIDs from the query API."""
    resp = httpx.post(
        f"http://localhost:{8000}/search",
        json={"query": query, "top_k": top_k},
        timeout=15.0,
    )
    resp.raise_for_status()
    return [r["pmid"] for r in resp.json()["results"]]


def recall_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(relevant & set(retrieved[:k])) / len(relevant)


def mrr(relevant: set[str], retrieved: list[str]) -> float:
    for rank, pmid in enumerate(retrieved, start=1):
        if pmid in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    def dcg(items):
        return sum(
            (1.0 if p in relevant else 0.0) / math.log2(i + 2)
            for i, p in enumerate(items[:k])
        )

    actual_dcg = dcg(retrieved)
    ideal = sorted([1 if p in relevant else 0 for p in retrieved[:k]], reverse=True)
    ideal_dcg = sum(v / math.log2(i + 2) for i, v in enumerate(ideal))
    return actual_dcg / ideal_dcg if ideal_dcg > 0 else 0.0


def _get_active_base_collection(conn) -> str:
    with conn.cursor() as cur:
        cur.execute("SELECT collection_name FROM active_base_version WHERE id = 1")
        row = cur.fetchone()
    return row[0] if row else settings.qdrant_base_collection


def run_eval(index_version: str | None = None, top_k: int = 10) -> dict:
    conn = _pg_conn()
    queries = _load_eval_queries(conn)

    if not queries:
        logger.warning("No eval queries found. Run: python -m eval.dataset --generate 200")
        return {}

    if index_version is None:
        index_version = _get_active_base_collection(conn)

    logger.info("Running eval on %d queries against index=%s", len(queries), index_version)

    recall_1_scores, recall_5_scores, recall_10_scores, mrr_scores, ndcg_scores = (
        [], [], [], [], [],
    )

    for i, q in enumerate(queries):
        relevant_pmids = set(q["relevant_pmids"])
        try:
            retrieved = _run_search(q["query_text"], top_k=top_k)
        except Exception as e:
            logger.warning("Search failed for query %s: %s", q["query_id"], e)
            continue

        recall_1_scores.append(recall_at_k(relevant_pmids, retrieved, 1))
        recall_5_scores.append(recall_at_k(relevant_pmids, retrieved, 5))
        recall_10_scores.append(recall_at_k(relevant_pmids, retrieved, 10))
        mrr_scores.append(mrr(relevant_pmids, retrieved))
        ndcg_scores.append(ndcg_at_k(relevant_pmids, retrieved, 10))

        if (i + 1) % 50 == 0:
            logger.info("Evaluated %d/%d queries", i + 1, len(queries))

    def _mean(lst):
        return sum(lst) / len(lst) if lst else 0.0

    results = {
        "run_id": str(uuid.uuid4()),
        "index_version": index_version,
        "recall_at_1": _mean(recall_1_scores),
        "recall_at_5": _mean(recall_5_scores),
        "recall_at_10": _mean(recall_10_scores),
        "mrr": _mean(mrr_scores),
        "ndcg_at_10": _mean(ndcg_scores),
        "n_queries": len(recall_1_scores),
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
    }

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO eval_runs
              (run_id, index_version, recall_at_1, recall_at_5, recall_at_10, mrr, ndcg_at_10)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (
                results["run_id"],
                results["index_version"],
                results["recall_at_1"],
                results["recall_at_5"],
                results["recall_at_10"],
                results["mrr"],
                results["ndcg_at_10"],
            ),
        )
    conn.commit()
    conn.close()

    logger.info(
        "Eval complete: recall@1=%.3f recall@5=%.3f recall@10=%.3f MRR=%.3f nDCG@10=%.3f",
        results["recall_at_1"],
        results["recall_at_5"],
        results["recall_at_10"],
        results["mrr"],
        results["ndcg_at_10"],
    )
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-version", type=str, default=None)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    results = run_eval(index_version=args.index_version, top_k=args.top_k)
    print(json.dumps(results, indent=2))
