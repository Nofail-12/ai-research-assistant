"""Tests for the health check endpoint."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_check_returns_200() -> None:
    """The health endpoint should always return HTTP 200."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200


def test_health_check_response_shape() -> None:
    """The health endpoint should return the expected JSON shape."""
    response = client.get("/api/v1/health")
    data = response.json()
    assert data["status"] == "ok"
    assert "app_name" in data
    assert data["version"] == "0.1.0"