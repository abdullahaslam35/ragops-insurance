# Scalable Insurance Policy RAGOps Platform

Production-oriented Retrieval-Augmented Generation (RAG) system with independent microservices, Qdrant vector storage, Redis caching, hybrid dense+lexical reranking, Prometheus/Grafana monitoring, Loki centralized logging, Ragas automated evaluation, Locust load testing, Kubernetes HPA manifests, and GitHub Actions CI/CD.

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

Optional bonus stack (RabbitMQ + Grafana Tempo):
```bash
docker compose --profile bonus up -d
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

## 3. API Documentation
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

### `POST /query` (`http://localhost:8000/query`)
```json
{
  "query": "Does international travel insurance cover medical emergencies?",
  "top_k": 5,
  "score_threshold": 0.58
}
```
Returns `answer`, `abstained`, `citations` (source + page number), `retrieved_chunks`, `stage_latencies_ms`, `total_latency_ms`, `tokens`, and `estimated_cost_usd`.

## 4. Dataset & 50-Question Evaluation
- **Policy PDFs (`datasets/policies/`)**: 5 UBL Insurers policy wording PDFs (`Domestic-Air-Travel-Policy-Wording.pdf`, `Policy-Wording-ScheduleEx.-Countries.pdf`, `Home-Insurance-Policy-Wording.pdf`, `Motor-Insurance-Policy-Wording.pdf`, `Personal-Accident-Insurance-Policy-Wording.pdf`).
- **Evaluation Dataset (`datasets/evaluation/questions_50.json`)**: 50 questions (15 simple factual, 10 complex/conditional, 10 cross-document, 5 exclusions/limitations, 5 unanswerable, 5 irrelevant).

## 5. Tests, Benchmarks & Graphs
```bash
# Unit & Reliability Tests
python -m pytest tests/unit/ -v
python -m pytest tests/reliability/ -v

# 50-Question Ragas Evaluation
python services/evaluation/evaluate.py --dataset datasets/evaluation/questions_50.json --gateway-url http://localhost:8000

# Locust Load Testing (1, 2, 4 replicas x 1..100 users)
./scripts/run_load_benchmarks.ps1

# Generate Comparison Graphs
python scripts/generate_graphs.py
```

## 6. Bonus Features Included
- **Redis Retrieval Caching** (`services/retrieval/app.py`)
- **Hybrid Dense + Lexical Reranking** (`RERANK_ENABLED=true`)
- **Kubernetes Deployments & HPA** (`infrastructure/k8s/`)
- **RabbitMQ & Grafana Tempo** (`docker-compose.yml --profile bonus`, `infrastructure/tempo/tempo.yml`)
- **CI/CD & Quality Regression Gate** (`.github/workflows/ci.yml`)
