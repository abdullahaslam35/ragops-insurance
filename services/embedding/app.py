import threading
import time
import uuid
from typing import Any, Dict, List

from fastapi import FastAPI, Header, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from config import settings
from logger import get_logger

logger = get_logger(settings.service_name, settings.log_level)
app = FastAPI(title="RAGOps Embedding Service", version="1.0.0")

EMBED_REQUESTS = Counter("embedding_requests_total", "Total embedding requests", ["status"])
EMBED_TEXTS = Counter("embedding_texts_total", "Total texts embedded")
EMBED_LATENCY = Histogram("embedding_latency_seconds", "Embedding generation latency")
EMBED_ERRORS = Counter("embedding_errors_total", "Total embedding errors")

_model: SentenceTransformer | None = None
_model_lock = threading.Lock()


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                logger.info(f"Loading embedding model: {settings.embedding_model}")
                _model = SentenceTransformer(settings.embedding_model, device="cpu")
    return _model


@app.on_event("startup")
def preload_model() -> None:
    get_model()


class EmbedRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=256)


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": settings.service_name,
        "model": settings.embedding_model,
        "dimension": settings.embedding_dimension,
    }


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/embed")
def embed(
    req: EmbedRequest,
    x_request_id: str | None = Header(default=None),
) -> Dict[str, Any]:
    request_id = x_request_id or str(uuid.uuid4())
    start = time.perf_counter()
    try:
        model = get_model()
        vectors = model.encode(
            req.texts,
            normalize_embeddings=settings.normalize_embeddings,
            show_progress_bar=False,
        )
        embeddings = [v.tolist() for v in vectors]
        elapsed = time.perf_counter() - start

        EMBED_REQUESTS.labels(status="success").inc()
        EMBED_TEXTS.inc(len(req.texts))
        EMBED_LATENCY.observe(elapsed)

        logger.info(
            "Generated embeddings",
            extra={
                "request_id": request_id,
                "batch_size": len(req.texts),
                "duration_ms": round(elapsed * 1000, 2),
            },
        )
        return {
            "embeddings": embeddings,
            "model": settings.embedding_model,
            "dimension": len(embeddings[0]) if embeddings else settings.embedding_dimension,
            "duration_ms": round(elapsed * 1000, 2),
        }
    except Exception as exc:
        EMBED_REQUESTS.labels(status="error").inc()
        EMBED_ERRORS.inc()
        logger.error(
            "Embedding failed",
            extra={"request_id": request_id, "error": str(exc)},
        )
        raise HTTPException(status_code=500, detail=f"Embedding failed: {exc}") from exc
