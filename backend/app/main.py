"""Application entrypoint: creates and configures the FastAPI app."""

from fastapi import FastAPI

from app.api.v1.documents import router as documents_router
from app.api.v1.extraction import router as extraction_router
from app.api.v1.health import router as health_router
from app.core.config import get_settings
from app.logging_config import configure_logging

settings = get_settings()
configure_logging(debug=settings.debug)

app = FastAPI(
    title=settings.app_name,
    description="RAG-based AI research assistant for students.",
    version="0.1.0",
)

app.include_router(health_router)
app.include_router(documents_router)
app.include_router(extraction_router)