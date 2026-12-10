import hashlib
import json
import time
import uuid
from typing import Any, Dict, List

import redis
from fastapi import FastAPI, Header, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

from config import settings
from logger import get_logger

logger = get_logger(settings.service_name, settings.log_level)
app = FastAPI(title="RAGOps Retrieval Service", version="1.0.0")

RETRIEVAL_REQUESTS = Counter("retrieval_requests_total", "Total retrieval requests", ["status"])
RETRIEVAL_LATENCY = Histogram("retrieval_latency_seconds", "End-to-end retrieval latency")
QDRANT_LATENCY = Histogram("retrieval_qdrant_latency_seconds", "Qdrant search latency")
CACHE_HITS = Counter("retrieval_cache_hits_total", "Retrieval Redis cache hits")
ABSTENTIONS = Counter("retrieval_abstentions_total", "Retrieval abstentions due to low score")


def get_qdrant_client() -> QdrantClient:
    return QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        timeout=settings.request_timeout_seconds,
    )


def get_redis_client() -> redis.Redis | None:
    if not settings.redis_enabled:
        return None
    try:
        return redis.Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            socket_timeout=1.0,
            decode_responses=True,
        )
    except Exception:
        return None


class RetrieveRequest(BaseModel):
    query_vector: List[float] = Field(..., min_length=1)
    top_k: int = Field(default=settings.top_k, ge=1, le=50)
    score_threshold: float = Field(default=settings.similarity_threshold, ge=0.0, le=1.0)
    query_text: str | None = None
    rerank: bool = Field(default=settings.rerank_enabled)


def hybrid_rerank(chunks: List[Dict[str, Any]], query_text: str | None) -> List[Dict[str, Any]]:
    if not query_text or not chunks:
        return chunks
    q_tokens = set(query_text.lower().split())
    if not q_tokens:
        return chunks
    for c in chunks:
        doc_tokens = set(c.get("text", "").lower().split())
        lexical = len(q_tokens & doc_tokens) / max(len(q_tokens), 1)
        c["hybrid_score"] = round(0.8 * c["score"] + 0.2 * lexical, 4)
    return sorted(chunks, key=lambda x: x.get("hybrid_score", x["score"]), reverse=True)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": settings.service_name}


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/retrieve")
def retrieve(
    req: RetrieveRequest,
    x_request_id: str | None = Header(default=None),
) -> Dict[str, Any]:
    request_id = x_request_id or str(uuid.uuid4())
    start = time.perf_counter()

    cache_key = None
    rclient = get_redis_client()
    if rclient is not None and req.query_text:
        raw_key = f"{req.query_text}:{req.top_k}:{req.score_threshold}"
        cache_key = f"rag:ret:{hashlib.sha256(raw_key.encode()).hexdigest()}"
        try:
            cached = rclient.get(cache_key)
            if cached:
                CACHE_HITS.inc()
                RETRIEVAL_REQUESTS.labels(status="cache_hit").inc()
                return json.loads(cached)
        except Exception:
            pass

    try:
        qclient = get_qdrant_client()
        q_start = time.perf_counter()
        hits = qclient.query_points(
            collection_name=settings.qdrant_collection,
            query=req.query_vector,
            limit=req.top_k,
            score_threshold=req.score_threshold,
            with_payload=True,
        ).points
        QDRANT_LATENCY.observe(time.perf_counter() - q_start)

        chunks = []
        doc_ids = []
        for h in hits:
            payload = h.payload or {}
            doc_id = payload.get("doc_id", "unknown")
            doc_ids.append(doc_id)
            chunks.append(
                {
                    "chunk_id": payload.get("chunk_id", str(h.id)),
                    "doc_id": doc_id,
                    "source": payload.get("source", "unknown"),
                    "page_number": payload.get("page_number", 0),
                    "section": payload.get("section", "General"),
                    "score": round(float(h.score), 4),
                    "text": payload.get("text", ""),
                }
            )

        if req.rerank:
            chunks = hybrid_rerank(chunks, req.query_text)

        abstain = len(chunks) == 0
        if abstain:
            ABSTENTIONS.inc()

        elapsed = time.perf_counter() - start
        RETRIEVAL_LATENCY.observe(elapsed)
        RETRIEVAL_REQUESTS.labels(status="success").inc()

        result = {
            "chunks": chunks,
            "abstain": abstain,
            "count": len(chunks),
            "duration_ms": round(elapsed * 1000, 2),
        }

        if rclient is not None and cache_key:
            try:
                rclient.setex(cache_key, settings.redis_ttl_seconds, json.dumps(result))
            except Exception:
                pass

        logger.info(
            "Retrieval completed",
            extra={
                "request_id": request_id,
                "retrieved_doc_ids": list(set(doc_ids)),
                "abstain": abstain,
                "duration_ms": round(elapsed * 1000, 2),
            },
        )
        return result
    except Exception as exc:
        RETRIEVAL_REQUESTS.labels(status="error").inc()
        logger.error("Retrieval failed", extra={"request_id": request_id, "error": str(exc)})
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {exc}") from exc
