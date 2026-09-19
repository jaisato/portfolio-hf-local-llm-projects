from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    log_level: str = "INFO"
    hf_home: str | None = None
    hf_token: str | None = None
    otel_exporter_otlp_endpoint: str = "http://localhost:4317"
    planner_backend: str = "rule"
    planner_model: str = "Qwen/Qwen3-0.6B"
    allow_remote_models: bool = False
    enable_4bit: bool = True
    sandbox_backend: str = "docker"
    skills_dir: str = "skills"
    work_dir: str = "work"
    api_port: int = 8010


@lru_cache
def get_settings() -> Settings:
    return Settings()
