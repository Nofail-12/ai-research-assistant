"""Health check endpoint used by orchestrators, load balancers, and monitoring."""

import logging

from fastapi import APIRouter
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["health"])


class HealthResponse(BaseModel):
    """Schema for the health check response.

    Defining this explicitly (instead of returning a raw dict) means
    FastAPI can validate the output and auto-generate accurate API
    documentation showing exactly what shape this endpoint returns.
    """

    status: str
    app_name: str
    version: str


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return the current health status of the service.

    This endpoint intentionally does no heavy work (no DB calls, no
    model loading checks) so it responds in milliseconds — that's
    what makes it reliable for frequent polling by load balancers.
    """
    logger.debug("Health check requested")
    return HealthResponse(status="ok", app_name="AI Research Assistant", version="0.1.0")