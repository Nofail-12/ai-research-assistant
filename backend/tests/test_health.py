"""Tests for the health check endpoint."""

from fastapi.testclient import TestClient

from app.core.config import Settings


def test_health_check_returns_200(client: TestClient) -> None:
    """The health endpoint should always return HTTP 200."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200


def test_health_check_response_shape(
    client: TestClient,
    test_settings: Settings,
) -> None:
    """The health endpoint should return the expected JSON shape."""
    response = client.get("/api/v1/health")
    data = response.json()

    assert data["status"] == "ok"
    assert data["app_name"] == test_settings.app_name
    assert data["version"] == test_settings.app_version
