"""
Parse PubMed XML batches from MinIO → structured dicts → Postgres.

Usage:
    python -m ingest.parser           # single-process
    python -m ingest.parser --workers 8
"""
import argparse
import gzip
import hashlib
import io
import json
import logging
from datetime import date
from typing import Iterator

import boto3
import psycopg2
import psycopg2.extras
from lxml import etree

from config import settings

logger = logging.getLogger(__name__)


def _s3_client():
    return boto3.client(
        "s3",
        endpoint_url=f"http://{settings.minio_endpoint}",
        aws_access_key_id=settings.minio_access_key,
        aws_secret_access_key=settings.minio_secret_key,
    )


def _parse_article(article_elem) -> dict | None:
    """Extract fields from a single <PubmedArticle> element."""
    try:
        pmid_elem = article_elem.find(".//PMID")
        if pmid_elem is None:
            return None
        pmid = pmid_elem.text.strip()

        title_elem = article_elem.find(".//ArticleTitle")
        title = "".join(title_elem.itertext()).strip() if title_elem is not None else ""

        abstract_parts = article_elem.findall(".//AbstractText")
        abstract = " ".join("".join(p.itertext()).strip() for p in abstract_parts).strip()
        if not abstract:
            return None

        mesh_terms = [
            mh.find("DescriptorName").text
            for mh in article_elem.findall(".//MeshHeading")
            if mh.find("DescriptorName") is not None
        ]

        pub_date_elem = article_elem.find(".//PubDate")
        pub_date = None
        if pub_date_elem is not None:
            year_e = pub_date_elem.find("Year")
            month_e = pub_date_elem.find("Month")
            day_e = pub_date_elem.find("Day")
            if year_e is not None:
                try:
                    month_map = {
                        "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
                        "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
                    }
                    year = int(year_e.text)
                    month = month_map.get(month_e.text, int(month_e.text)) if month_e is not None else 1
                    day = int(day_e.text) if day_e is not None else 1
                    pub_date = date(year, month, day)
                except (ValueError, TypeError):
                    pass

        content = f"{title}\n{abstract}"
        content_hash = hashlib.sha256(content.encode()).hexdigest()

        return {
            "pmid": pmid,
            "title": title,
            "abstract": abstract,
            "mesh_terms": mesh_terms,
            "pub_date": pub_date,
            "content_hash": content_hash,
        }
    except Exception as e:
        logger.warning("Failed to parse article: %s", e)
        return None


def iter_articles_from_xml(xml_bytes: bytes) -> Iterator[dict]:
    """Yield parsed article dicts from raw PubMed XML."""
    root = etree.fromstring(xml_bytes)
    for article in root.findall(".//PubmedArticle"):
        parsed = _parse_article(article)
        if parsed:
            yield parsed


def _list_minio_keys() -> list[str]:
    s3 = _s3_client()
    paginator = s3.get_paginator("list_objects_v2")
    keys = []
    for page in paginator.paginate(Bucket=settings.minio_bucket_raw):
        for obj in page.get("Contents", []):
            keys.append(obj["Key"])
    return keys


def _load_and_decompress(key: str) -> bytes:
    s3 = _s3_client()
    obj = s3.get_object(Bucket=settings.minio_bucket_raw, Key=key)
    with gzip.open(io.BytesIO(obj["Body"].read())) as f:
        return f.read()


UPSERT_SQL = """
INSERT INTO documents (pmid, title, abstract, mesh_terms, pub_date, content_hash, minio_key)
VALUES %s
ON CONFLICT (pmid) DO UPDATE SET
    title = EXCLUDED.title,
    abstract = EXCLUDED.abstract,
    mesh_terms = EXCLUDED.mesh_terms,
    pub_date = EXCLUDED.pub_date,
    content_hash = EXCLUDED.content_hash,
    updated_at = NOW()
WHERE documents.content_hash != EXCLUDED.content_hash
"""


def parse_all(workers: int = 1) -> int:
    conn = psycopg2.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
    )
    conn.autocommit = False

    keys = _list_minio_keys()
    logger.info("Found %d object(s) in MinIO to parse", len(keys))

    total = 0
    for key in keys:
        logger.info("Parsing %s", key)
        xml_bytes = _load_and_decompress(key)
        articles = list(iter_articles_from_xml(xml_bytes))

        rows = [
            (
                a["pmid"],
                a["title"],
                a["abstract"],
                json.dumps(a["mesh_terms"]),
                a["pub_date"],
                a["content_hash"],
                key,
            )
            for a in articles
        ]

        with conn.cursor() as cur:
            psycopg2.extras.execute_values(cur, UPSERT_SQL, rows, page_size=500)
        conn.commit()
        total += len(rows)
        logger.info("Upserted %d documents (total=%d)", len(rows), total)

    conn.close()
    logger.info("Parsing complete: %d documents stored", total)
    return total


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    parse_all(workers=args.workers)
