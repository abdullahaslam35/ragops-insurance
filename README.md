# Scalable Insurance Policy RAGOps Platform

Production-oriented Retrieval-Augmented Generation (RAG) system with independent microservices, Qdrant vector storage, Redis caching, Prometheus/Grafana monitoring, Loki centralized logging, Ragas automated evaluation, and Locust load testing.

## 1. Prerequisites
- Docker & Docker Compose
- Python 3.11+ (for local tests, evaluation, and Streamlit frontend)
- LLM API key (`GROQ_API_KEY` / `OPENAI_API_KEY` / `GEMINI_API_KEY`) or `LLM_PROVIDER=simulated` for infrastructure benchmarking.

## 2. Quickstart Deployment
```bash
cp .env.example .env
# Edit .env to set LLM_PROVIDER and LLM_API_KEY
docker compose up --build -d
```

Initialize Qdrant collection & ingest policy PDFs:
```bash
python infrastructure/qdrant/init_collection.py
curl -X POST http://localhost:8004/ingest/directory -H "Content-Type: application/json" -d '{"directory": "/data/policies"}'
```

Launch the Streamlit Frontend:
```bash
pip install -r frontend/requirements.txt
streamlit run frontend/app.py
```

## 3. Service Endpoints
| Service | Port | Key Endpoints |
|---|---|---|
| API Gateway | `8000` | `POST /query`, `GET /health`, `GET /metrics` |
| Embedding | `8001` | `POST /embed`, `GET /health`, `GET /metrics` |
| Retrieval | `8002` | `POST /retrieve`, `GET /health`, `GET /metrics` |
| Generation | `8003` | `POST /generate`, `GET /health`, `GET /metrics` |
| Ingestion | `8004` | `POST /ingest/file`, `POST /ingest/directory`, `GET /health`, `GET /metrics` |
| Qdrant | `6333` | REST & `/metrics` |
| Prometheus | `9090` | `/targets`, `/alerts` |
| Grafana | `3000` | Dashboards (`admin`/`admin`) |
| Loki | `3100` | Centralized JSON logs |

## 4. Running Tests & Benchmarks
```bash
# Unit & Reliability Tests
python -m pytest tests/unit/ tests/reliability/ -v

# 50-Question Ragas Evaluation
python services/evaluation/evaluate.py --dataset datasets/evaluation/questions_50.json --gateway-url http://localhost:8000

# Locust Load Testing (1, 2, 4 replicas x 1..100 users)
./scripts/run_load_benchmarks.ps1
```
