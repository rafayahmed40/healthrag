"""
Query API — POST /search

Embeds the query, fans out to base + delta Qdrant collections (merger.py),
hydrates results with document metadata from Postgres, and returns ranked chunks.

Usage:
    uvicorn query.api:app --host 0.0.0.0 --port 8000

Demo:
    curl -X POST http://localhost:8000/search \
      -H "Content-Type: application/json" \
      -d '{"query": "metformin renal function", "top_k": 10}'
"""
import logging
from contextlib import asynccontextmanager

import httpx
import psycopg2
import psycopg2.extras
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram, make_asgi_app
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny

from config import settings
from query.merger import merged_search

logger = logging.getLogger(__name__)

# ── Prometheus metrics ─────────────────────────────────────────────────────────
query_latency = Histogram(
    "healthrag_query_duration_seconds",
    "End-to-end query latency",
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5],
)
queries_total = Counter("healthrag_queries_total", "Total search queries")
delta_hits = Counter("healthrag_delta_hits_total", "Queries where delta contributed top results")

_qdrant_client: AsyncQdrantClient | None = None
_pg_conn = None


def _get_pg():
    global _pg_conn
    if _pg_conn is None or _pg_conn.closed:
        _pg_conn = psycopg2.connect(
            host=settings.postgres_host,
            port=settings.postgres_port,
            dbname=settings.postgres_db,
            user=settings.postgres_user,
            password=settings.postgres_password,
        )
    return _pg_conn


def _get_active_base_collection() -> str:
    try:
        conn = _get_pg()
        with conn.cursor() as cur:
            cur.execute("SELECT collection_name FROM active_base_version WHERE id = 1")
            row = cur.fetchone()
        return row[0] if row else settings.qdrant_base_collection
    except Exception:
        return settings.qdrant_base_collection


async def _embed_query(query: str) -> list[float]:
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{settings.embed_service_url}/embed",
            json={"texts": [query]},
            timeout=10.0,
        )
    resp.raise_for_status()
    return resp.json()["embeddings"][0]


def _hydrate_with_metadata(results: list[dict]) -> list[dict]:
    if not results:
        return []
    pmids = list({r["pmid"] for r in results})
    conn = _get_pg()
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(
            "SELECT pmid, title, mesh_terms, pub_date FROM documents WHERE pmid = ANY(%s)",
            (pmids,),
        )
        doc_meta = {row["pmid"]: dict(row) for row in cur.fetchall()}

    for r in results:
        meta = doc_meta.get(r["pmid"], {})
        r["title"] = meta.get("title", "")
        r["pub_date"] = str(meta.get("pub_date", ""))
    return results


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _qdrant_client
    _qdrant_client = AsyncQdrantClient(
        host=settings.qdrant_host, port=settings.qdrant_port
    )
    yield
    await _qdrant_client.close()


app = FastAPI(title="HealthRAG Query API", version="0.1.0", lifespan=lifespan)

metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)
Instrumentator().instrument(app).expose(app, endpoint="/metrics-http")


# ── Request / Response models ──────────────────────────────────────────────────

class SearchFilter(BaseModel):
    mesh_terms: list[str] | None = None
    pub_date_year_min: int | None = None
    pub_date_year_max: int | None = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=10, ge=1, le=100)
    filter: SearchFilter = Field(default_factory=SearchFilter)


class ChunkResult(BaseModel):
    score: float
    pmid: str
    chunk_id: str
    chunk_idx: int
    title: str
    pub_date: str
    mesh_terms: list[str]
    source: str


class SearchResponse(BaseModel):
    query: str
    results: list[ChunkResult]
    total: int


def _build_qdrant_filter(f: SearchFilter) -> Filter | None:
    conditions = []
    if f.mesh_terms:
        conditions.append(
            FieldCondition(key="mesh_terms", match=MatchAny(any=f.mesh_terms))
        )
    if not conditions:
        return None
    return Filter(must=conditions)


@app.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest):
    import time
    start = time.perf_counter()
    queries_total.inc()

    query_vec = await _embed_query(req.query)
    qdrant_filter = _build_qdrant_filter(req.filter)
    active_base = _get_active_base_collection()

    raw_results = await merged_search(
        client=_qdrant_client,
        active_base_collection=active_base,
        query_vector=query_vec,
        top_k=req.top_k,
        qdrant_filter=qdrant_filter,
    )

    has_delta = any(r.get("source") == settings.qdrant_delta_collection for r in raw_results)
    if has_delta:
        delta_hits.inc()

    hydrated = _hydrate_with_metadata(raw_results)
    elapsed = time.perf_counter() - start
    query_latency.observe(elapsed)

    return SearchResponse(
        query=req.query,
        results=[ChunkResult(**r) for r in hydrated],
        total=len(hydrated),
    )


@app.get("/health")
def health():
    return {"status": "ok", "base_collection": _get_active_base_collection()}
