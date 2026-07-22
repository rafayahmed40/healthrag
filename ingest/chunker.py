"""
Token-aware document chunker using tiktoken (cl100k_base).

Chunk config: 256 tokens per chunk, 32-token overlap.
Computes chunk_hash = sha256(chunk_text).
Writes chunks to Postgres.

Usage:
    python -m ingest.chunker --all
    python -m ingest.chunker --pmid 12345678
"""
import argparse
import hashlib
import logging
from typing import Iterator

import psycopg2
import psycopg2.extras
import tiktoken

from config import settings

logger = logging.getLogger(__name__)

CHUNK_SIZE = 256      # tokens
CHUNK_OVERLAP = 32    # tokens
ENCODING = "cl100k_base"


def _get_encoder():
    return tiktoken.get_encoding(ENCODING)


def chunk_text(text: str, encoder=None) -> list[str]:
    """Split text into overlapping token-bounded chunks."""
    if encoder is None:
        encoder = _get_encoder()

    tokens = encoder.encode(text)
    if not tokens:
        return []

    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + CHUNK_SIZE, len(tokens))
        chunk_tokens = tokens[start:end]
        chunks.append(encoder.decode(chunk_tokens))
        if end == len(tokens):
            break
        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


def chunk_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _iter_documents(conn, pmid: str | None = None) -> Iterator[tuple[str, str, str]]:
    """Yield (pmid, title, abstract) rows from Postgres."""
    with conn.cursor() as cur:
        if pmid:
            cur.execute("SELECT pmid, title, abstract FROM documents WHERE pmid = %s", (pmid,))
        else:
            cur.execute("SELECT pmid, title, abstract FROM documents ORDER BY pmid")
        for row in cur:
            yield row


UPSERT_CHUNK_SQL = """
INSERT INTO chunks (pmid, chunk_idx, chunk_text, chunk_hash)
VALUES %s
ON CONFLICT (pmid, chunk_idx) DO UPDATE SET
    chunk_text = EXCLUDED.chunk_text,
    chunk_hash = EXCLUDED.chunk_hash,
    embedded_at = NULL
WHERE chunks.chunk_hash != EXCLUDED.chunk_hash
"""

DELETE_STALE_SQL = """
DELETE FROM chunks
WHERE pmid = %s AND chunk_idx >= %s
"""


def chunk_document(pmid: str, title: str, abstract: str, encoder=None) -> list[dict]:
    """Chunk a document's title+abstract and return chunk dicts."""
    full_text = f"{title}\n\n{abstract}"
    texts = chunk_text(full_text, encoder=encoder)
    return [
        {
            "pmid": pmid,
            "chunk_idx": i,
            "chunk_text": t,
            "chunk_hash": chunk_hash(t),
        }
        for i, t in enumerate(texts)
    ]


def chunk_all(pmid: str | None = None) -> int:
    encoder = _get_encoder()
    conn = psycopg2.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
    )

    total_chunks = 0
    docs = list(_iter_documents(conn, pmid))
    logger.info("Chunking %d document(s)", len(docs))

    for doc_pmid, title, abstract in docs:
        chunks = chunk_document(doc_pmid, title, abstract, encoder=encoder)
        if not chunks:
            continue

        rows = [(c["pmid"], c["chunk_idx"], c["chunk_text"], c["chunk_hash"]) for c in chunks]

        with conn.cursor() as cur:
            psycopg2.extras.execute_values(cur, UPSERT_CHUNK_SQL, rows, page_size=500)
            # Remove any stale chunks beyond the current chunk count
            cur.execute(DELETE_STALE_SQL, (doc_pmid, len(chunks)))
        conn.commit()
        total_chunks += len(chunks)

    conn.close()
    logger.info("Chunking complete: %d chunks written", total_chunks)
    return total_chunks


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--pmid", type=str, default=None)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    chunk_all(pmid=args.pmid)
