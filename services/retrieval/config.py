from pydantic_settings import BaseSettings


class RetrievalSettings(BaseSettings):
    service_name: str = "retrieval-service"
    qdrant_host: str = "qdrant"
    qdrant_port: int = 6333
    qdrant_collection: str = "insurance_policies"
    top_k: int = 5
    similarity_threshold: float = 0.35
    rerank_enabled: bool = False
    redis_enabled: bool = True
    redis_host: str = "redis"
    redis_port: int = 6379
    redis_ttl_seconds: int = 300
    request_timeout_seconds: float = 15.0
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = RetrievalSettings()
