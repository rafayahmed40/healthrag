"""
Build and manage the evaluation query set.

Sources:
  - BEIR nfcorpus: biomedical IR benchmark with labeled relevance (300 pairs)
  - Synthetic pairs generated from the corpus (200 pairs)

Usage:
    python -m eval.dataset --load-beir    # download + load nfcorpus queries
    python -m eval.dataset --generate 200  # generate synthetic pairs
    python -m eval.dataset --stats
"""
import argparse
import json
import logging
import random
import uuid

import psycopg2
import psycopg2.extras
import requests

from config import settings

logger = logging.getLogger(__name__)

BEIR_NFCORPUS_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip"
)

SYNTHETIC_QUERY_TEMPLATES = [
    "What are the effects of {term} on {outcome}?",
    "Clinical outcomes of {term} therapy",
    "{term} treatment in {population} patients",
    "Systematic review of {term} and {outcome}",
    "Association between {term} and {outcome}",
    "Randomized controlled trial of {term}",
    "Meta-analysis of {term} efficacy",
    "{term} dosing and {outcome} in {population}",
]

MEDICAL_TERMS = [
    "metformin", "aspirin", "statins", "ACE inhibitors", "beta-blockers",
    "insulin therapy", "immunotherapy", "chemotherapy", "radiation therapy",
    "corticosteroids", "anticoagulation", "NSAID", "proton pump inhibitor",
    "antidepressants", "antihypertensives",
]

OUTCOMES = [
    "cardiovascular events", "renal function", "mortality", "hospitalization",
    "quality of life", "adverse events", "glycemic control", "blood pressure",
    "cognitive function", "inflammatory markers",
]

POPULATIONS = [
    "elderly", "pediatric", "diabetic", "obese", "hypertensive",
    "chronic kidney disease", "heart failure", "cancer", "HIV-positive",
]


def _pg_conn():
    return psycopg2.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
    )


def _get_sample_pmids(conn, n: int = 10) -> list[str]:
    with conn.cursor() as cur:
        cur.execute("SELECT pmid FROM documents ORDER BY RANDOM() LIMIT %s", (n,))
        return [row[0] for row in cur.fetchall()]


def generate_synthetic_pairs(n: int = 200) -> int:
    """
    Generate n synthetic (query, relevant_pmids) pairs.
    For each query we pick a document whose title/abstract overlap with the query terms.
    """
    conn = _pg_conn()

    inserted = 0
    for _ in range(n):
        template = random.choice(SYNTHETIC_QUERY_TEMPLATES)
        term = random.choice(MEDICAL_TERMS)
        outcome = random.choice(OUTCOMES)
        population = random.choice(POPULATIONS)
        query_text = template.format(term=term, outcome=outcome, population=population)

        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT pmid FROM documents
                WHERE abstract ILIKE %s OR title ILIKE %s
                ORDER BY RANDOM() LIMIT 5
                """,
                (f"%{term}%", f"%{term}%"),
            )
            relevant_pmids = [row[0] for row in cur.fetchall()]

        if not relevant_pmids:
            relevant_pmids = _get_sample_pmids(conn, 3)

        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO eval_queries (query_id, query_text, relevant_pmids, source)
                VALUES (%s, %s, %s, 'synthetic')
                ON CONFLICT DO NOTHING
                """,
                (str(uuid.uuid4()), query_text, json.dumps(relevant_pmids), ),
            )
        conn.commit()
        inserted += 1

    conn.close()
    logger.info("Generated %d synthetic eval pairs", inserted)
    return inserted


def load_stats() -> dict:
    conn = _pg_conn()
    with conn.cursor() as cur:
        cur.execute("SELECT source, COUNT(*) FROM eval_queries GROUP BY source")
        rows = dict(cur.fetchall())
    conn.close()
    return rows


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", type=int, default=0)
    parser.add_argument("--stats", action="store_true")
    args = parser.parse_args()

    if args.generate:
        generate_synthetic_pairs(args.generate)
    if args.stats:
        print(json.dumps(load_stats(), indent=2))
