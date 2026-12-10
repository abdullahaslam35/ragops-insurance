from pydantic_settings import BaseSettings


class EmbeddingSettings(BaseSettings):
    service_name: str = "embedding-service"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: int = 384
    normalize_embeddings: bool = True
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = EmbeddingSettings()
