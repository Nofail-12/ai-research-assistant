"""Shared pytest fixtures for backend tests."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.main import app


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    """Create isolated settings for each test run."""
    return Settings(
        upload_dir=tmp_path / "uploads",
        vector_store_path=tmp_path / "vector_store",
        vector_store_backend="memory",
        debug=False,
        app_name="AI Research Assistant",
        app_version="0.1.0",
    )


@pytest.fixture()
def client(test_settings: Settings) -> Iterator[TestClient]:
    """Provide a TestClient with dependency overrides."""

    def override_get_settings() -> Settings:
        return test_settings

    app.dependency_overrides[get_settings] = override_get_settings
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()
