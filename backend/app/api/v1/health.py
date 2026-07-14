"""Health check endpoint used by orchestrators, load balancers, and monitoring."""

import logging

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["health"])


class HealthResponse(BaseModel):
    """Schema for the health check response."""

    status: str
    app_name: str
    version: str


@router.get("/health", response_model=HealthResponse)
def health_check(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return the current health status of the service.

    This endpoint intentionally avoids any heavy I/O so it stays fast
    and reliable for load balancers and uptime monitors.
    """
    logger.debug("Health check requested")
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
    )
