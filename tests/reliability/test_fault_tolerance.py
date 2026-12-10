import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[2]


_MODULE_CACHE = {}


def load_module(name: str, path: Path):
    key = str(path.resolve())
    if key in _MODULE_CACHE:
        return _MODULE_CACHE[key]
    if name in sys.modules:
        return sys.modules[name]
    for mod_name in ("config", "logger", "parser", "chunker"):
        sys.modules.pop(mod_name, None)
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _MODULE_CACHE[key] = mod
    return mod


def test_invalid_pdf_logged_without_crash():
    ing_mod = load_module("ingestion_app", ROOT_DIR / "services" / "ingestion" / "app.py")
    client = TestClient(ing_mod.app)
    resp = client.post(
        "/ingest/file",
        files={"file": ("corrupt.pdf", b"not-a-pdf", "application/pdf")},
    )
    assert resp.status_code == 400
    # Service remains healthy after invalid upload
    assert client.get("/health").status_code == 200


def test_duplicate_pdf_prevented(monkeypatch):
    ing_mod = load_module("ingestion_app_dup", ROOT_DIR / "services" / "ingestion" / "app.py")
    monkeypatch.setattr(ing_mod, "get_qdrant_client", lambda: MagicMock())
    monkeypatch.setattr(ing_mod, "is_duplicate_hash", lambda client, h: True)

    client = TestClient(ing_mod.app)
    resp = client.post(
        "/ingest/file",
        files={"file": ("policy.pdf", b"%PDF-1.4 dummy", "application/pdf")},
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "duplicate_skipped"


def test_llm_unavailable_graceful_503(monkeypatch):
    gen_mod = load_module("generation_app", ROOT_DIR / "services" / "generation" / "app.py")
    monkeypatch.setattr(gen_mod.settings, "llm_provider", "groq")
    monkeypatch.setattr(gen_mod.settings, "llm_api_key", "")

    client = TestClient(gen_mod.app)
    resp = client.post(
        "/generate",
        json={
            "query": "Is flight delay covered?",
            "chunks": [
                {
                    "doc_id": "d1",
                    "source": "doc.pdf",
                    "page_number": 1,
                    "section": "SEC",
                    "score": 0.9,
                    "text": "Flight delay is covered.",
                }
            ],
        },
    )
    assert resp.status_code == 503
    assert "unavailable" in resp.json()["detail"].lower()


def test_relevant_context_unavailable_abstains():
    gen_mod = load_module("generation_app", ROOT_DIR / "services" / "generation" / "app.py")
    client = TestClient(gen_mod.app)
    resp = client.post("/generate", json={"query": "Bitcoin price?", "chunks": []})
    assert resp.status_code == 200
    assert resp.json()["abstained"] is True
