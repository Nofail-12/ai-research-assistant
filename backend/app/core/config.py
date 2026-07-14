"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings, populated from environment variables."""

    app_name: str = "AI Research Assistant"
    app_version: str = "0.1.0"
    app_env: str = "development"
    debug: bool = True

    upload_dir: Path = Path("storage/uploads")
    max_upload_size_mb: int = 20
    allowed_content_types: tuple[str, ...] = ("application/pdf",)

    # --- New: chunking settings ---
    chunk_size: int = 500
    chunk_overlap: int = 50

    # --- New: embedding settings ---
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = 32
    normalize_embeddings: bool = True

    # --- New: vector store settings ---
    vector_store_backend: str = "memory"
    vector_store_path: Path = Path("storage/vector_store")
    vector_store_collection_name: str = "student_documents"
    vector_top_k: int = 5
    vector_search_overfetch_factor: int = 5

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
