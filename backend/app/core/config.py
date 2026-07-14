"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings, populated from environment variables."""

    app_name: str = "AI Research Assistant"
    app_env: str = "development"
    debug: bool = True

    # --- New: upload-related settings ---
    upload_dir: Path = Path("storage/uploads")
    max_upload_size_mb: int = 20
    allowed_content_types: tuple[str, ...] = ("application/pdf",)

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()