import time
import uuid
from typing import Any, Dict, List

import httpx
from fastapi import FastAPI, Header, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from config import settings
from logger import get_logger

logger = get_logger(settings.service_name, settings.log_level)
app = FastAPI(title="RAGOps Generation Service", version="1.0.0")

GEN_REQUESTS = Counter("generation_requests_total", "Total generation requests", ["status"])
GEN_LATENCY = Histogram("generation_latency_seconds", "LLM generation latency")
GEN_TOKENS = Counter("generation_tokens_total", "Total LLM tokens", ["type"])
GEN_COST = Counter("generation_cost_usd_total", "Estimated LLM API cost in USD")
GEN_ERRORS = Counter("generation_errors_total", "Total LLM generation errors")
GEN_ABSTENTIONS = Counter("generation_abstentions_total", "Total abstained responses")

ABSTENTION_TEXT = (
    "I do not have sufficient information in the provided insurance policy documents "
    "to answer this question."
)


class ContextChunk(BaseModel):
    doc_id: str
    source: str
    page_number: int
    section: str = "General"
    score: float = 0.0
    text: str


class GenerateRequest(BaseModel):
    query: str = Field(..., min_length=1)
    chunks: List[ContextChunk] = Field(default_factory=list)


def build_prompt(query: str, chunks: List[ContextChunk]) -> str:
    context_blocks = []
    for i, c in enumerate(chunks, start=1):
        context_blocks.append(
            f"[{i}] Source: {c.source} | Page: {c.page_number} | Section: {c.section}\n{c.text}"
        )
    context_str = "\n\n".join(context_blocks)
    return (
        "You are an Insurance Policy Assistant. Answer the user's question ONLY using the "
        "policy excerpts provided below. Cite sources inline as [Source: <filename>, Page <page>]. "
        "If the excerpts do not contain enough information to answer, reply exactly with: "
        f'"{ABSTENTION_TEXT}"\n\n'
        f"Policy Excerpts:\n{context_str}\n\n"
        f"Question: {query}\nAnswer:"
    )


def call_llm_with_retries(prompt: str, chunks: List[ContextChunk]) -> tuple[str, int, int]:
    provider = settings.llm_provider.lower()
    if provider == "simulated":
        top = chunks[0]
        answer = (
            f"Based on {top.source} (Page {top.page_number}), {top.text[:220]}... "
            f"[Source: {top.source}, Page {top.page_number}]"
        )
        return answer, len(prompt.split()), len(answer.split())

    if not settings.llm_api_key:
        raise RuntimeError("LLM_API_KEY is not configured.")

    last_exc: Exception | None = None
    for attempt in range(settings.llm_max_retries + 1):
        try:
            with httpx.Client(timeout=settings.llm_timeout_seconds) as client:
                if provider in ("groq", "openai"):
                    base_url = (
                        "https://api.groq.com/openai/v1/chat/completions"
                        if provider == "groq"
                        else "https://api.openai.com/v1/chat/completions"
                    )
                    resp = client.post(
                        base_url,
                        headers={"Authorization": f"Bearer {settings.llm_api_key}"},
                        json={
                            "model": settings.llm_model,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.1,
                        },
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    text = data["choices"][0]["message"]["content"].strip()
                    usage = data.get("usage", {})
                    return (
                        text,
                        int(usage.get("prompt_tokens", len(prompt.split()))),
                        int(usage.get("completion_tokens", len(text.split()))),
                    )
                elif provider == "gemini":
                    url = (
                        f"https://generativelanguage.googleapis.com/v1beta/models/"
                        f"{settings.llm_model}:generateContent?key={settings.llm_api_key}"
                    )
                    resp = client.post(
                        url,
                        json={"contents": [{"parts": [{"text": prompt}]}]},
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                    return text, len(prompt.split()), len(text.split())
                else:
                    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")
        except Exception as exc:
            last_exc = exc
            if attempt < settings.llm_max_retries:
                time.sleep(0.5 * (2**attempt))
    raise RuntimeError(f"LLM API failed after {settings.llm_max_retries + 1} attempts: {last_exc}")


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": settings.service_name, "provider": settings.llm_provider}


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/generate")
def generate(
    req: GenerateRequest,
    x_request_id: str | None = Header(default=None),
) -> Dict[str, Any]:
    request_id = x_request_id or str(uuid.uuid4())
    start = time.perf_counter()

    if not req.chunks:
        GEN_ABSTENTIONS.inc()
        GEN_REQUESTS.labels(status="abstained").inc()
        return {
            "answer": ABSTENTION_TEXT,
            "abstained": True,
            "citations": [],
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_cost_usd": 0.0,
            "duration_ms": round((time.perf_counter() - start) * 1000, 2),
        }

    prompt = build_prompt(req.query, req.chunks)
    try:
        answer, in_tok, out_tok = call_llm_with_retries(prompt, req.chunks)
        elapsed = time.perf_counter() - start
        cost = (in_tok / 1000.0) * settings.input_cost_per_1k_tokens + (
            out_tok / 1000.0
        ) * settings.output_cost_per_1k_tokens
        abstained = ABSTENTION_TEXT.lower() in answer.lower()

        GEN_LATENCY.observe(elapsed)
        GEN_TOKENS.labels(type="input").inc(in_tok)
        GEN_TOKENS.labels(type="output").inc(out_tok)
        GEN_COST.inc(cost)
        if abstained:
            GEN_ABSTENTIONS.inc()
        GEN_REQUESTS.labels(status="success").inc()

        citations = [
            {
                "doc_id": c.doc_id,
                "source": c.source,
                "page_number": c.page_number,
                "section": c.section,
                "score": c.score,
            }
            for c in req.chunks
        ]

        logger.info(
            "Generation completed",
            extra={
                "request_id": request_id,
                "provider": settings.llm_provider,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "abstain": abstained,
                "duration_ms": round(elapsed * 1000, 2),
            },
        )
        return {
            "answer": answer,
            "abstained": abstained,
            "citations": [] if abstained else citations,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "estimated_cost_usd": round(cost, 8),
            "duration_ms": round(elapsed * 1000, 2),
        }
    except Exception as exc:
        GEN_ERRORS.inc()
        GEN_REQUESTS.labels(status="error").inc()
        logger.error("Generation failed", extra={"request_id": request_id, "error": str(exc)})
        raise HTTPException(status_code=503, detail=f"LLM service unavailable: {exc}") from exc
