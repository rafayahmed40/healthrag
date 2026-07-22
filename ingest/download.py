"""
Download PubMed abstracts via NCBI E-utilities and store raw XML in MinIO.

Usage:
    python -m ingest.download --count 10000
    python -m ingest.download --count 200000 --workers 8
"""
import argparse
import gzip
import io
import logging
import time
from pathlib import Path

import boto3
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings

logger = logging.getLogger(__name__)

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
BATCH_SIZE = 200  # NCBI recommends <=500 per request


def _s3_client():
    return boto3.client(
        "s3",
        endpoint_url=f"http://{settings.minio_endpoint}",
        aws_access_key_id=settings.minio_access_key,
        aws_secret_access_key=settings.minio_secret_key,
    )


@retry(stop=stop_after_attempt(5), wait=wait_exponential(min=2, max=30))
def _esearch(query: str, retmax: int, retstart: int) -> list[str]:
    params = {
        "db": "pubmed",
        "term": query,
        "retmax": retmax,
        "retstart": retstart,
        "retmode": "json",
        "usehistory": "n",
        "email": settings.ncbi_email,
    }
    if settings.ncbi_api_key:
        params["api_key"] = settings.ncbi_api_key

    resp = requests.get(ESEARCH_URL, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()["esearchresult"]["idlist"]


@retry(stop=stop_after_attempt(5), wait=wait_exponential(min=2, max=30))
def _efetch_xml(pmids: list[str]) -> bytes:
    params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "rettype": "abstract",
        "retmode": "xml",
        "email": settings.ncbi_email,
    }
    if settings.ncbi_api_key:
        params["api_key"] = settings.ncbi_api_key

    resp = requests.post(EFETCH_URL, data=params, timeout=60)
    resp.raise_for_status()
    return resp.content


def download_and_store(count: int = 10_000) -> int:
    """Download up to `count` PubMed abstracts, store each batch as gzipped XML in MinIO."""
    s3 = _s3_client()

    # Broad biomedical query to get diverse abstracts
    query = "hasabstract[text] AND english[lang] AND (2010:2024[pdat])"
    logger.info("Searching PubMed for up to %d documents", count)

    stored = 0
    retstart = 0

    while stored < count:
        batch = min(BATCH_SIZE, count - stored)
        pmids = _esearch(query, retmax=batch, retstart=retstart)
        if not pmids:
            logger.info("No more PMIDs returned, stopping at %d", stored)
            break

        xml_bytes = _efetch_xml(pmids)

        key = f"batch_{retstart:08d}.xml.gz"
        compressed = gzip.compress(xml_bytes)
        s3.put_object(
            Bucket=settings.minio_bucket_raw,
            Key=key,
            Body=io.BytesIO(compressed),
            ContentType="application/gzip",
        )

        stored += len(pmids)
        retstart += len(pmids)
        logger.info("Stored %d/%d documents (key=%s)", stored, count, key)

        # Respect NCBI rate limits: 3 req/s without key, 10/s with key
        delay = 0.11 if settings.ncbi_api_key else 0.34
        time.sleep(delay)

    logger.info("Download complete: %d documents stored in MinIO", stored)
    return stored


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=10_000)
    args = parser.parse_args()
    download_and_store(args.count)
