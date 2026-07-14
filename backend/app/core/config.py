"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings, populated from environment variables.

    Using Pydantic's BaseSettings means every field is validated and
    type-checked at startup. If a required variable is missing or has
    the wrong type, the app fails fast with a clear error instead of
    crashing mysteriously later during a request.
    """

    app_name: str = "AI Research Assistant"
    app_env: str = "development"
    debug: bool = True

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance.

    lru_cache ensures we parse environment variables only once per
    process, not on every request. FastAPI will call this function
    via dependency injection wherever settings are needed.
    """
    return Settings()