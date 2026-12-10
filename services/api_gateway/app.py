import time
import uuid
from typing import Any, Dict

import httpx
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from config import settings
from logger import get_logger

logger = get_logger(settings.service_name, settings.log_level)
app = FastAPI(title="RAGOps API Gateway", version="1.0.0")

GW_REQUESTS = Counter("gateway_requests_total", "Total gateway requests", ["status"])
GW_E2E_LATENCY = Histogram("gateway_e2e_latency_seconds", "End-to-end query latency")
GW_STAGE_LATENCY = Histogram(
    "gateway_stage_latency_seconds", "Per-stage latency", ["stage"]
)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(default=settings.top_k, ge=1, le=20)
    score_threshold: float = Field(default=settings.similarity_threshold, ge=0.0, le=1.0)


def post_with_retry(url: str, payload: Dict[str, Any], request_id: str) -> Dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(settings.max_retries + 1):
        try:
            with httpx.Client(timeout=settings.gateway_timeout_seconds) as client:
                resp = client.post(url, json=payload, headers={"X-Request-ID": request_id})
                resp.raise_for_status()
                return resp.json()
        except Exception as exc:
            last_exc = exc
            if attempt < settings.max_retries:
                time.sleep(0.2 * (attempt + 1))
    raise RuntimeError(f"Downstream call to {url} failed: {last_exc}")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "service": settings.service_name}


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/query")
def query_rag(req: QueryRequest) -> Dict[str, Any]:
    request_id = str(uuid.uuid4())
    e2e_start = time.perf_counter()
    stage_latencies_ms: Dict[str, float] = {}

    try:
        # 1. Embed query
        t0 = time.perf_counter()
        emb_data = post_with_retry(
            f"{settings.embedding_service_url.rstrip('/')}/embed",
            {"texts": [req.query]},
            request_id,
        )
        emb_sec = time.perf_counter() - t0
        GW_STAGE_LATENCY.labels(stage="embedding").observe(emb_sec)
        stage_latencies_ms["embedding_ms"] = round(emb_sec * 1000, 2)
        query_vector = emb_data["embeddings"][0]

        # 2. Retrieve chunks
        t1 = time.perf_counter()
        ret_data = post_with_retry(
            f"{settings.retrieval_service_url.rstrip('/')}/retrieve",
            {
                "query_vector": query_vector,
                "top_k": req.top_k,
                "score_threshold": req.score_threshold,
                "query_text": req.query,
            },
            request_id,
        )
        ret_sec = time.perf_counter() - t1
        GW_STAGE_LATENCY.labels(stage="retrieval").observe(ret_sec)
        stage_latencies_ms["retrieval_ms"] = round(ret_sec * 1000, 2)

        # 3. Generate answer
        t2 = time.perf_counter()
        gen_data = post_with_retry(
            f"{settings.generation_service_url.rstrip('/')}/generate",
            {"query": req.query, "chunks": ret_data.get("chunks", [])},
            request_id,
        )
        gen_sec = time.perf_counter() - t2
        GW_STAGE_LATENCY.labels(stage="generation").observe(gen_sec)
        stage_latencies_ms["generation_ms"] = round(gen_sec * 1000, 2)

        e2e_sec = time.perf_counter() - e2e_start
        GW_E2E_LATENCY.observe(e2e_sec)
        GW_REQUESTS.labels(status="success").inc()

        logger.info(
            "Query processed",
            extra={
                "request_id": request_id,
                "duration_ms": round(e2e_sec * 1000, 2),
                "abstained": gen_data.get("abstained", False),
                "status": "success",
            },
        )
        return {
            "request_id": request_id,
            "query": req.query,
            "answer": gen_data["answer"],
            "abstained": gen_data["abstained"],
            "citations": gen_data.get("citations", []),
            "retrieved_chunks": ret_data.get("chunks", []),
            "stage_latencies_ms": stage_latencies_ms,
            "total_latency_ms": round(e2e_sec * 1000, 2),
            "tokens": {
                "input": gen_data.get("input_tokens", 0),
                "output": gen_data.get("output_tokens", 0),
            },
            "estimated_cost_usd": gen_data.get("estimated_cost_usd", 0.0),
        }
    except Exception as exc:
        GW_REQUESTS.labels(status="error").inc()
        logger.error("Gateway query failed", extra={"request_id": request_id, "error": str(exc)})
        raise HTTPException(status_code=502, detail=f"Query pipeline failed: {exc}") from exc
