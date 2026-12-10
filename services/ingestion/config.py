from pydantic_settings import BaseSettings


class IngestionSettings(BaseSettings):
    service_name: str = "ingestion-service"
    qdrant_host: str = "qdrant"
    qdrant_port: int = 6333
    qdrant_collection: str = "insurance_policies"
    embedding_service_url: str = "http://embedding:8001"
    chunk_size_tokens: int = 512
    chunk_overlap_ratio: float = 0.10
    ingestion_workers: int = 2
    ingestion_batch_SIZE: int = 16
    request_timeout_seconds: float = 120.0
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = IngestionSettings()
