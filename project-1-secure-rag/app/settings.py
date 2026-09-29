from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "local"
    log_level: str = "INFO"

    hf_home: str | None = None
    hf_cache_dir: str | None = None
    hf_token: str | None = None

    qdrant_mode: Literal["remote", "local"] = "remote"
    qdrant_url: str = "http://localhost:6333"
    qdrant_local_path: str = "/data/qdrant"
    collection_name: str = "secure_rag_docs"
    # Directorio raíz desde el que `/ingest` puede leer documentos. La API no
    # acepta rutas fuera de él: sin este límite, cualquier cliente podía
    # indexar /etc o el home del servicio y leerlo después con `/ask`.
    docs_root: str = "data/docs"

    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    llm_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    enable_4bit: bool = True
    allow_remote_models: bool = False

    top_k: int = 5
    chunk_size: int = 900
    chunk_overlap: int = 120
    max_new_tokens: int = 384
    request_max_chars: int = Field(default=4000, ge=100, le=20000)


@lru_cache
def get_settings() -> Settings:
    return Settings()
