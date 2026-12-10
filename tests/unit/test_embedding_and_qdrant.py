import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "services" / "embedding"))
sys.path.insert(0, str(ROOT_DIR / "infrastructure" / "qdrant"))

import app as embedding_app  # noqa: E402
from init_collection import init_qdrant_collection  # noqa: E402


def test_embedding_health_and_embed(monkeypatch):
    mock_model = MagicMock()
    mock_model.encode.return_value = np.array([[0.1] * 384, [0.2] * 384], dtype=np.float32)
    monkeypatch.setattr(embedding_app, "get_model", lambda: mock_model)

    client = TestClient(embedding_app.app)
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    embed_resp = client.post("/embed", json={"texts": ["motor insurance", "home insurance"]})
    assert embed_resp.status_code == 200
    data = embed_resp.json()
    assert len(data["embeddings"]) == 2
    assert data["dimension"] == 384

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "embedding_requests_total" in metrics_resp.text


def test_qdrant_init_collection_idempotent():
    qclient = QdrantClient(":memory:")
    created_first = init_qdrant_collection(
        collection_name="test_policies",
        vector_size=384,
        shard_number=2,
        replication_factor=1,
        client=qclient,
    )
    assert created_first is True

    created_second = init_qdrant_collection(
        collection_name="test_policies",
        vector_size=384,
        shard_number=2,
        replication_factor=1,
        client=qclient,
    )
    assert created_second is False
