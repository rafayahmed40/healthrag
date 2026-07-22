"""
Embedding microservice — wraps all-MiniLM-L6-v2 as a FastAPI endpoint.

Endpoints:
    POST /embed   body: {"texts": ["...", ...]}  → {"embeddings": [[...], ...]}
    GET  /health
    GET  /metrics  (Prometheus)

Usage (standalone):
    uvicorn embed.embedder:app --host 0.0.0.0 --port 8001

Usage (as a library):
    from embed.embedder import embed_batch
    vecs = embed_batch(["some text", "other text"])
"""
import logging
import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram, make_asgi_app
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from config import settings

logger = logging.getLogger(__name__)

# ── Prometheus metrics ─────────────────────────────────────────────────────────
embed_batch_duration = Histogram(
    "embed_batch_duration_seconds",
    "Time to embed a batch of texts",
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
)
chunks_embedded_total = Counter(
    "chunks_embedded_total",
    "Total number of chunks embedded",
)
embedding_cost_usd_total = Counter(
    "embedding_cost_usd_total",
    "Simulated embedding cost in USD (at text-embedding-3-small rates)",
)

# Cost model: $0.02 / 1M tokens, approximated at ~20 tokens per chunk avg
COST_PER_TOKEN = 0.02 / 1_000_000

_model: SentenceTransformer | None = None


def _load_model() -> SentenceTransformer:
    global _model
    if _model is None:
        logger.info("Loading model: %s", settings.embed_model)
        _model = SentenceTransformer(settings.embed_model)
        logger.info("Model loaded. Embedding dim: %d", _model.get_sentence_embedding_dimension())
    return _model


def embed_batch(texts: list[str], batch_size: int | None = None) -> np.ndarray:
    """Embed a list of texts; returns (N, D) float32 array."""
    if not texts:
        return np.empty((0, settings.qdrant_vector_dim), dtype=np.float32)

    batch_size = batch_size or settings.embed_batch_size
    model = _load_model()

    start = time.perf_counter()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    elapsed = time.perf_counter() - start

    embed_batch_duration.observe(elapsed)
    chunks_embedded_total.inc(len(texts))

    # Approximate token count and cost
    token_estimate = sum(len(t.split()) * 1.3 for t in texts)
    embedding_cost_usd_total.inc(token_estimate * COST_PER_TOKEN)

    return embeddings.astype(np.float32)


# ── FastAPI app ────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_model()
    yield


app = FastAPI(title="HealthRAG Embed Service", version="0.1.0", lifespan=lifespan)

metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)
Instrumentator().instrument(app).expose(app, endpoint="/metrics-http")


class EmbedRequest(BaseModel):
    texts: list[str]
    batch_size: int = 32


class EmbedResponse(BaseModel):
    embeddings: list[list[float]]
    model: str
    dim: int


@app.post("/embed", response_model=EmbedResponse)
def embed_endpoint(req: EmbedRequest):
    if not req.texts:
        raise HTTPException(status_code=422, detail="texts must not be empty")
    if len(req.texts) > 1024:
        raise HTTPException(status_code=422, detail="max 1024 texts per request")

    vecs = embed_batch(req.texts, batch_size=req.batch_size)
    return EmbedResponse(
        embeddings=vecs.tolist(),
        model=settings.embed_model,
        dim=int(vecs.shape[1]),
    )


@app.get("/health")
def health():
    return {"status": "ok", "model": settings.embed_model}
