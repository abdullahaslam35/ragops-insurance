# Qdrant Vector Database Configuration

## Single-Node Persistence vs. Distributed Deployment

- **Single-Node Persistence (Default Docker Compose)**:
  - Runs one Qdrant container with a persistent Docker volume (`qdrant_storage:/qdrant/storage`).
  - Supports multiple logical shards (`QDRANT_SHARD_NUMBER=2`) and payload indexes (`doc_id`, `file_hash`, `page_number`).
  - **Limitation**: A single node does **not** provide distributed fault tolerance. If the single Qdrant container stops, vector search is unavailable until it restarts.

- **Distributed Qdrant Deployment (Sharding & Replication)**:
  - Requires a multi-node Qdrant cluster (e.g., 2+ Qdrant peer nodes with `--uri` / `--bootstrap` in distributed mode) and `QDRANT_REPLICATION_FACTOR >= 2`.
  - With `replication_factor=2` across 2+ nodes, if one Qdrant node fails, the surviving node continues serving read/search queries.
