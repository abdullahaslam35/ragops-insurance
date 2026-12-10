from pydantic_settings import BaseSettings


class GenerationSettings(BaseSettings):
    service_name: str = "generation-service"
    llm_provider: str = "groq"  # groq | openai | gemini | simulated
    llm_api_key: str = ""
    llm_model: str = "llama-3.1-8b-instant"
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 2
    input_cost_per_1k_tokens: float = 0.00005
    output_cost_per_1k_tokens: float = 0.00008
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = GenerationSettings()
