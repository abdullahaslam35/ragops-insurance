# System Architecture

```mermaid
flowchart LR
    UI["Streamlit Frontend (:8501)"] --> GW["API Gateway (:8000)"]

    subgraph Online["Online Query Pipeline"]
        GW --> EMB["Embedding Service (:8001)"]
        GW --> RET["Retrieval Service (:8002)"]
        GW --> GEN["Generation Service (:8003)"]
        RET <--> REDIS["Redis Cache (:6379)"]
        RET --> QDRANT["Qdrant Vector DB (:6333)"]
    end

    subgraph Offline["Offline Ingestion Pipeline"]
        PDF["UBL Policy PDFs"] --> ING["Ingestion Service (:8004)"]
        ING --> EMB
        ING --> QDRANT
    end

    subgraph Observability["Monitoring & Logging"]
        PROM["Prometheus (:9090)"] --> GRAF["Grafana (:3000)"]
        PROMTAIL["Promtail"] --> LOKI["Loki (:3100)"] --> GRAF
    end
```

## Two Independently Deployable Pipelines
1. **Offline Ingestion Pipeline (`services/ingestion`)**:
   - Parses PDFs with `pymupdf`, computes SHA-256 hashes for duplicate prevention, cleans text, detects section headings, chunks into configurable token windows (256/512/1024) with overlap (0%/10%/20%), calls `services/embedding`, and upserts vectors + metadata into Qdrant.
   - Runs independently so online queries are never blocked during ingestion.
2. **Online Query Pipeline (`api_gateway` -> `embedding` -> `retrieval` -> `generation`)**:
   - `api_gateway` validates requests, injects `X-Request-ID`, and orchestrates downstream calls with timeouts and bounded retries.
   - `retrieval` queries Qdrant (with optional Redis caching) and triggers abstention when no chunks meet `SIMILARITY_THRESHOLD`.
   - `generation` builds a strict grounding prompt with inline citations (`[Source: <file>, Page <n>]`) and abstains when context is insufficient.

## Qdrant: Single-Node Persistence vs. Distributed Deployment
- The default `docker-compose.yml` deploys a **single Qdrant node** with persistent volume `qdrant_storage` and logical sharding (`QDRANT_SHARD_NUMBER=2`).
- Single-node deployment does **not** provide distributed fault tolerance; true node-failure resilience requires a multi-node Qdrant cluster with `QDRANT_REPLICATION_FACTOR >= 2`.
