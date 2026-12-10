import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

ROOT_DIR = Path(__file__).resolve().parents[2]


def load_module(name: str, path: Path):
    import sys

    for mod_name in ("config", "logger"):
        sys.modules.pop(mod_name, None)
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_retrieval_and_abstention(monkeypatch):
    ret_mod = load_module("retrieval_app", ROOT_DIR / "services" / "retrieval" / "app.py")
    qclient = QdrantClient(":memory:")
    qclient.create_collection(
        collection_name="insurance_policies",
        vectors_config=qmodels.VectorParams(size=4, distance=qmodels.Distance.COSINE),
    )
    qclient.upsert(
        collection_name="insurance_policies",
        points=[
            qmodels.PointStruct(
                id=1,
                vector=[1.0, 0.0, 0.0, 0.0],
                payload={
                    "chunk_id": "c1",
                    "doc_id": "Domestic-Air-Travel",
                    "source": "Domestic-Air-Travel-Policy-Wording.pdf",
                    "page_number": 3,
                    "section": "COVERAGE",
                    "text": "Flight delay over 4 hours is covered.",
                },
            )
        ],
    )
    monkeypatch.setattr(ret_mod, "get_qdrant_client", lambda: qclient)
    monkeypatch.setattr(ret_mod, "get_redis_client", lambda: None)

    client = TestClient(ret_mod.app)
    resp = client.post(
        "/retrieve",
        json={"query_vector": [1.0, 0.0, 0.0, 0.0], "top_k": 3, "score_threshold": 0.5},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["abstain"] is False
    assert data["count"] == 1
    assert data["chunks"][0]["page_number"] == 3

    # Orthogonal vector -> low score -> abstain
    resp_abs = client.post(
        "/retrieve",
        json={"query_vector": [0.0, 1.0, 0.0, 0.0], "top_k": 3, "score_threshold": 0.5},
    )
    assert resp_abs.status_code == 200
    assert resp_abs.json()["abstain"] is True


def test_generation_simulated_and_abstention(monkeypatch):
    gen_mod = load_module("generation_app", ROOT_DIR / "services" / "generation" / "app.py")
    monkeypatch.setattr(gen_mod.settings, "llm_provider", "simulated")
    client = TestClient(gen_mod.app)

    # Empty chunks -> abstain
    resp_empty = client.post("/generate", json={"query": "Bitcoin price?", "chunks": []})
    assert resp_empty.status_code == 200
    assert resp_empty.json()["abstained"] is True

    # With chunk -> grounded answer + citation
    resp_ok = client.post(
        "/generate",
        json={
            "query": "Is flight delay covered?",
            "chunks": [
                {
                    "doc_id": "Domestic-Air-Travel",
                    "source": "Domestic-Air-Travel-Policy-Wording.pdf",
                    "page_number": 3,
                    "section": "COVERAGE",
                    "score": 0.92,
                    "text": "Flight delay over 4 hours is covered up to PKR 10,000.",
                }
            ],
        },
    )
    assert resp_ok.status_code == 200
    body = resp_ok.json()
    assert body["abstained"] is False
    assert len(body["citations"]) == 1
    assert "Domestic-Air-Travel-Policy-Wording.pdf" in body["answer"]


def test_api_gateway_orchestration(monkeypatch):
    gw_mod = load_module("gateway_app", ROOT_DIR / "services" / "api_gateway" / "app.py")

    def fake_post(url, payload, request_id):
        if url.endswith("/embed"):
            return {"embeddings": [[0.1, 0.2, 0.3, 0.4]]}
        if url.endswith("/retrieve"):
            return {
                "chunks": [
                    {
                        "doc_id": "Domestic-Air-Travel",
                        "source": "Domestic-Air-Travel-Policy-Wording.pdf",
                        "page_number": 3,
                        "section": "COVERAGE",
                        "score": 0.9,
                        "text": "Flight delay covered.",
                    }
                ],
                "abstain": False,
            }
        if url.endswith("/generate"):
            return {
                "answer": "Flight delay is covered [Source: Domestic-Air-Travel-Policy-Wording.pdf, Page 3].",
                "abstained": False,
                "citations": [{"source": "Domestic-Air-Travel-Policy-Wording.pdf", "page_number": 3}],
                "input_tokens": 20,
                "output_tokens": 12,
                "estimated_cost_usd": 0.000002,
            }
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(gw_mod, "post_with_retry", fake_post)
    client = TestClient(gw_mod.app)
    resp = client.post("/query", json={"query": "Is flight delay covered?", "top_k": 5})
    assert resp.status_code == 200
    data = resp.json()
    assert data["abstained"] is False
    assert "embedding_ms" in data["stage_latencies_ms"]
    assert "retrieval_ms" in data["stage_latencies_ms"]
    assert "generation_ms" in data["stage_latencies_ms"]
