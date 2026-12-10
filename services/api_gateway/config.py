from pydantic_settings import BaseSettings


class GatewaySettings(BaseSettings):
    service_name: str = "api-gateway"
    embedding_service_url: str = "http://embedding:8001"
    retrieval_service_url: str = "http://retrieval:8002"
    generation_service_url: str = "http://generation:8003"
    top_k: int = 5
    similarity_threshold: float = 0.35
    gateway_timeout_seconds: float = 45.0
    max_retries: int = 1
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = GatewaySettings()
