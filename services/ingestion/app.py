import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import httpx
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from chunker import TextChunk, chunk_pages
from config import settings
from logger import get_logger
from parser import InvalidPDFError, compute_sha256, parse_pdf_bytes

logger = get_logger(settings.service_name, settings.log_level)

app = FastAPI(title="RAGOps Ingestion Service", version="1.0.0")

# Prometheus Metrics
INGEST_DOCS_TOTAL = Counter(
    "ingestion_documents_total", "Total documents processed", ["status"]
)
INGEST_CHUNKS_TOTAL = Counter(
    "ingestion_chunks_total", "Total chunks indexed"
)
INGEST_ERRORS_TOTAL = Counter(
    "ingestion_errors_total", "Total ingestion errors", ["reason"]
)
INGEST_DURATION = Histogram(
    "ingestion_duration_seconds", "Document ingestion duration in seconds"
)
INGEST_THROUGHPUT = Gauge(
    "ingestion_throughput_chunks_per_sec", "Last batch ingestion throughput (chunks/sec)"
)


def get_qdrant_client() -> QdrantClient:
    return QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        timeout=settings.request_timeout_seconds,
    )


def is_duplicate_hash(client: QdrantClient, file_hash: str) -> bool:
    try:
        collections = [c.name for c in client.get_collections().collections]
        if settings.qdrant_collection not in collections:
            return False
        res, _ = client.scroll(
            collection_name=settings.qdrant_collection,
            scroll_filter=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="file_hash", match=qmodels.MatchValue(value=file_hash)
                    )
                ]
            ),
            limit=1,
        )
        return len(res) > 0
    except Exception:
        return False


def embed_texts(texts: List[str], request_id: str) -> List[List[float]]:
    url = f"{settings.embedding_service_url.rstrip('/')}/embed"
    with httpx.Client(timeout=settings.request_timeout_seconds) as client:
        resp = client.post(url, json={"texts": texts}, headers={"X-Request-ID": request_id})
        resp.raise_for_status()
        return resp.json()["embeddings"]


def index_chunks(client: QdrantClient, chunks: List[TextChunk], request_id: str) -> int:
    batch_size = settings.ingestion_batch_SIZE
    total_indexed = 0
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        embeddings = embed_texts([c.text for c in batch], request_id)
        points = [
            qmodels.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, c.chunk_id)),
                vector=vec,
                payload={
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "source": c.source,
                    "page_number": c.page_number,
                    "section": c.section,
                    "chunk_index": c.chunk_index,
                    "file_hash": c.file_hash,
                    "text": c.text,
                },
            )
            for c, vec in zip(batch, embeddings)
        ]
        client.upsert(collection_name=settings.qdrant_collection, points=points)
        total_indexed += len(points)
    return total_indexed


def process_pdf_bytes(
    data: bytes,
    filename: str,
    request_id: str,
    chunk_size: int | None = None,
    overlap_ratio: float | None = None,
) -> Dict[str, Any]:
    start = time.perf_counter()
    file_hash = compute_sha256(data)
    qclient = get_qdrant_client()

    if is_duplicate_hash(qclient, file_hash):
        INGEST_DOCS_TOTAL.labels(status="duplicate_skipped").inc()
        logger.info(
            "Duplicate document skipped",
            extra={"request_id": request_id, "doc_id": filename, "status": "duplicate_skipped"},
        )
        return {"filename": filename, "status": "duplicate_skipped", "chunks_indexed": 0}

    pages = parse_pdf_bytes(data, filename)
    chunks = chunk_pages(
        pages,
        chunk_size_tokens=chunk_size or settings.chunk_size_tokens,
        overlap_ratio=overlap_ratio if overlap_ratio is not None else settings.chunk_overlap_ratio,
    )
    indexed = index_chunks(qclient, chunks, request_id)
    elapsed = max(time.perf_counter() - start, 1e-6)

    INGEST_DOCS_TOTAL.labels(status="success").inc()
    INGEST_CHUNKS_TOTAL.inc(indexed)
    INGEST_DURATION.observe(elapsed)
    INGEST_THROUGHPUT.set(indexed / elapsed)

    logger.info(
        "Document ingested successfully",
        extra={
            "request_id": request_id,
            "doc_id": pages[0].doc_id,
            "status": "success",
            "chunks_count": indexed,
            "duration_ms": round(elapsed * 1000, 2),
        },
    )
    return {
        "filename": filename,
        "doc_id": pages[0].doc_id,
        "status": "success",
        "pages": len(pages),
        "chunks_indexed": indexed,
        "duration_ms": round(elapsed * 1000, 2),
    }


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": settings.service_name}


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/ingest/file")
async def ingest_file(
    file: UploadFile = File(...),
    chunk_size: int | None = None,
    overlap_ratio: float | None = None,
) -> Dict[str, Any]:
    request_id = str(uuid.uuid4())
    filename = file.filename or "uploaded.pdf"
    data = await file.read()
    try:
        return process_pdf_bytes(data, filename, request_id, chunk_size, overlap_ratio)
    except InvalidPDFError as exc:
        INGEST_ERRORS_TOTAL.labels(reason="invalid_pdf").inc()
        INGEST_DOCS_TOTAL.labels(status="failed").inc()
        logger.error(
            "Invalid PDF uploaded",
            extra={"request_id": request_id, "doc_id": filename, "error": str(exc)},
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        INGEST_ERRORS_TOTAL.labels(reason="internal_error").inc()
        INGEST_DOCS_TOTAL.labels(status="failed").inc()
        logger.error(
            "Ingestion failed",
            extra={"request_id": request_id, "doc_id": filename, "error": str(exc)},
        )
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc


class DirectoryIngestRequest(BaseModel):
    directory: str
    chunk_size: int | None = None
    overlap_ratio: float | None = None


@app.post("/ingest/directory")
def ingest_directory(req: DirectoryIngestRequest) -> Dict[str, Any]:
    request_id = str(uuid.uuid4())
    dir_path = Path(req.directory)
    if not dir_path.is_dir():
        raise HTTPException(status_code=400, detail=f"Directory not found: {req.directory}")

    pdf_files = sorted(dir_path.glob("*.pdf"))
    results: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=settings.ingestion_workers) as pool:
        futures = {
            pool.submit(
                process_pdf_bytes,
                p.read_bytes(),
                p.name,
                f"{request_id}-{idx}",
                req.chunk_size,
                req.overlap_ratio,
            ): p.name
            for idx, p in enumerate(pdf_files)
        }
        for fut in as_completed(futures):
            fname = futures[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                INGEST_ERRORS_TOTAL.labels(reason="worker_error").inc()
                results.append({"filename": fname, "status": "failed", "error": str(exc)})

    return {"total_files": len(pdf_files), "results": results}
