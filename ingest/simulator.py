"""
Document update simulator — publishes realistic edit events to Kafka.

Randomly applies one of:
  (a) edit title          → ~5% of chunks change
  (b) edit abstract para  → ~20-40% of chunks change
  (c) add new doc
  (d) delete doc

Usage:
    python -m ingest.simulator --rate 100    # 100 updates/minute
"""
import argparse
import hashlib
import json
import logging
import random
import time
import uuid

import psycopg2
from kafka import KafkaProducer

from config import settings

logger = logging.getLogger(__name__)

WORDS = [
    "clinical", "trial", "patient", "outcome", "treatment", "analysis",
    "cohort", "randomized", "placebo", "biomarker", "efficacy", "adverse",
    "therapy", "intervention", "retrospective", "prospective", "systematic",
    "meta-analysis", "control", "significant", "association", "risk",
]


def _random_sentence() -> str:
    length = random.randint(8, 20)
    return " ".join(random.choices(WORDS, k=length)).capitalize() + "."


def _random_paragraph() -> str:
    return " ".join(_random_sentence() for _ in range(random.randint(3, 7)))


def _get_random_pmid(conn) -> str | None:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT pmid FROM documents ORDER BY RANDOM() LIMIT 1"
        )
        row = cur.fetchone()
    return row[0] if row else None


def _get_document(conn, pmid: str) -> dict | None:
    with conn.cursor() as cur:
        cur.execute("SELECT pmid, title, abstract FROM documents WHERE pmid = %s", (pmid,))
        row = cur.fetchone()
    if row is None:
        return None
    return {"pmid": row[0], "title": row[1], "abstract": row[2]}


def _apply_edit_title(doc: dict) -> str:
    words = doc["title"].split()
    if len(words) > 3:
        idx = random.randint(0, len(words) - 1)
        words[idx] = random.choice(WORDS).capitalize()
    return f"{' '.join(words)}\n\n{doc['abstract']}"


def _apply_edit_abstract(doc: dict) -> str:
    paragraphs = doc["abstract"].split(". ")
    if len(paragraphs) > 1:
        idx = random.randint(0, len(paragraphs) - 1)
        paragraphs[idx] = _random_paragraph()
    new_abstract = ". ".join(paragraphs)
    return f"{doc['title']}\n\n{new_abstract}"


def _apply_new_doc() -> dict:
    fake_pmid = f"SIM{uuid.uuid4().hex[:10].upper()}"
    title = _random_sentence()
    abstract = " ".join(_random_paragraph() for _ in range(3))
    content = f"{title}\n\n{abstract}"
    return {
        "pmid": fake_pmid,
        "title": title,
        "abstract": abstract,
        "content_hash": hashlib.sha256(content.encode()).hexdigest(),
        "new_content": content,
    }


def run_simulator(rate: int = 100) -> None:
    """Emit `rate` document-change events per minute to Kafka."""
    producer = KafkaProducer(
        bootstrap_servers=settings.kafka_bootstrap_servers,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )

    conn = psycopg2.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
    )

    interval = 60.0 / rate
    total_sent = 0

    logger.info("Simulator running at %d updates/minute (interval=%.3fs)", rate, interval)

    try:
        while True:
            op_roll = random.random()

            if op_roll < 0.05:
                # (c) Add new document
                new_doc = _apply_new_doc()
                msg = {"pmid": new_doc["pmid"], "op": "upsert", "new_content": new_doc["new_content"]}

            elif op_roll < 0.08:
                # (d) Delete a document
                pmid = _get_random_pmid(conn)
                if pmid:
                    msg = {"pmid": pmid, "op": "delete"}
                else:
                    continue

            else:
                pmid = _get_random_pmid(conn)
                if pmid is None:
                    time.sleep(interval)
                    continue

                doc = _get_document(conn, pmid)
                if doc is None:
                    continue

                if op_roll < 0.35:
                    # (a) Edit title — few chunks change
                    new_content = _apply_edit_title(doc)
                else:
                    # (b) Edit abstract paragraph — more chunks change
                    new_content = _apply_edit_abstract(doc)

                msg = {"pmid": pmid, "op": "upsert", "new_content": new_content}

            producer.send(settings.kafka_topic_doc_changed, value=msg)
            total_sent += 1

            if total_sent % 100 == 0:
                logger.info("Simulator: sent %d events", total_sent)

            time.sleep(interval)

    except KeyboardInterrupt:
        logger.info("Simulator stopped after %d events", total_sent)
    finally:
        producer.flush()
        conn.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", type=int, default=100, help="Updates per minute")
    args = parser.parse_args()
    run_simulator(rate=args.rate)
