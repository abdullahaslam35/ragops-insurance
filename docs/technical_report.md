# Technical Report: Scalable Insurance Policy RAGOps Platform

## 1. System Architecture
The platform separates **offline document ingestion** (`services/ingestion`) from **online query processing** (`api_gateway` -> `embedding` -> `retrieval` -> `generation`), sharing a persistent **Qdrant** vector database and **Redis** cache. All services expose Prometheus `/metrics` endpoints and emit structured JSON logs collected by Promtail and **Grafana Loki**.

## 2. Dataset Observations
- **Source**: UBL Insurers Policy Wordings (`https://ublinsurers.com/media/policy-wordings`), 5 PDFs downloaded to `datasets/policies/`.
- **Text-extractable PDFs**:
  - `Domestic-Air-Travel-Policy-Wording.pdf`: 19 pages, 34,425 chars → **19 chunks indexed**.
  - `Policy-Wording-ScheduleEx.-Countries.pdf`: 23 pages, 56,807 chars → **25 chunks indexed**.
- **Scanned Image PDFs**:
  - `Home-Insurance-Policy-Wording.pdf` (14 pages), `Motor-Insurance-Policy-Wording.pdf` (3 pages), and `Personal-Accident-Insurance-Policy-Wording.pdf` (3 pages) contain 0 extractable text characters and are gracefully rejected by `InvalidPDFError` without crashing ingestion.

## 3. Verified Results (Observed)
- **Unit Tests (`tests/unit/`)**: **8/8 passed** (`test_ingestion.py` 3/3, `test_embedding_and_qdrant.py` 2/2, `test_online_pipeline.py` 3/3).
- **Reliability & Fault-Tolerance Tests (`tests/reliability/`)**: **4/4 passed** (`test_invalid_pdf_logged_without_crash`, `test_duplicate_pdf_prevented`, `test_llm_unavailable_graceful_503`, `test_relevant_context_unavailable_abstains`).
- **Live End-to-End Query (Groq `openai/gpt-oss-20b`)**:
  - Grounded query (*"Does international travel insurance cover medical emergencies?"*): `abstained=false`, cited `[Source: Domestic-Air-Travel-Policy-Wording.pdf, Page 5]`, total latency `1615.1 ms` (`embedding=403.42 ms`, `retrieval=59.79 ms`, `generation=1151.56 ms`), `3,133` input / `320` output tokens (`$0.000182`).
  - Out-of-domain query (*"What is the price of Bitcoin today?"* with `SIMILARITY_THRESHOLD=0.58`): `abstained=true`, total latency `56.51 ms`.

## 4. Bottleneck Analysis
1. **CPU Embedding Inference**: `BAAI/bge-small-en-v1.5` on CPU is the primary ingestion bottleneck (~53–59s per 19–25 chunk PDF) and benefits directly from horizontal scaling (`EMBEDDING_REPLICAS=2..4`).
2. **External LLM API Latency & Rate Limits**: LLM generation accounts for ~71% of end-to-end query latency (`1151 ms` out of `1615 ms`) and is subject to external provider RPM/TPM limits.

## 5. Security & Limitations
- API keys are stored in `.env` (excluded from Git via `.gitignore`) and never logged.
- Single-node Qdrant persistence does not provide multi-node fault tolerance.
- Scanned image PDFs require an OCR stage (e.g., Tesseract / PaddleOCR) before text chunking.

## 6. Future Improvements
- Add OCR fallback in `services/ingestion/parser.py` for scanned policy PDFs.
- Add hybrid dense + BM25 sparse search and cross-encoder reranking.
- Deploy a multi-node Qdrant cluster (`QDRANT_REPLICATION_FACTOR >= 2`) or Kubernetes HPA.

## 7. Live Demonstration
1. `cp .env.example .env` (set `LLM_PROVIDER` and `LLM_API_KEY`).
2. `docker compose up --build -d`
3. `python infrastructure/qdrant/init_collection.py`
4. `curl -X POST http://localhost:8004/ingest/directory -H "Content-Type: application/json" -d '{"directory": "/data/policies"}'`
5. `streamlit run frontend/app.py` → open `http://localhost:8501`, Grafana `http://localhost:3000`, Prometheus `http://localhost:9090`.
