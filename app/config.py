from __future__ import annotations

import os
from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import ConfigDict


class Settings(BaseSettings):
    app_name: str = "mini-analyst-agent"
    # Base directories
    project_root: Path = Path(__file__).resolve().parent.parent
    data_root: Path = project_root / "sevvy_mini_corpus_v1" / "data"
    storage_root: Path = project_root / "storage"

    # SQLite
    sqlite_path: Path = storage_root / "app.db"

    # Index paths
    index_root: Path = storage_root / "index"
    tfidf_index_path: Path = index_root / "tfidf_index.pkl"
    tfidf_meta_path: Path = index_root / "tfidf_chunks.jsonl"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Groq API for embeddings
    groq_api_key: str | None = None
    groq_model: str = "mixtral-8x7b-32768"
    use_hybrid_retrieval: bool = True

    model_config = ConfigDict(
        env_prefix="MAA_",
        env_file=".env",
        extra="ignore",
    )


settings = Settings()
settings.storage_root.mkdir(parents=True, exist_ok=True)
settings.index_root.mkdir(parents=True, exist_ok=True)
