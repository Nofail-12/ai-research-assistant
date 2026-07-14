"""Tests for the embeddings endpoint."""

from collections.abc import Sequence

from fastapi.testclient import TestClient

from app.api.v1.embeddings import get_embedding_service
from app.core.config import Settings
from app.main import app
from app.services.embedding_service import EmbeddingService


class FakeEmbeddingModel:
    """Deterministic fake encoder used for integration tests."""

    def encode(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int,
        show_progress_bar: bool,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
    ) -> list[list[float]]:
        """Return predictable vectors for test assertions."""
        return [[float(len(text)), 1.0] for text in sentences]


def test_embeddings_batch_endpoint_returns_vectors(client: TestClient, test_settings: Settings) -> None:
    """The API should return embeddings for each submitted chunk."""
    service = EmbeddingService(
        settings=test_settings,
        model=FakeEmbeddingModel(),
        model_name="fake-model",
    )

    def override_embedding_service() -> EmbeddingService:
        return service

    app.dependency_overrides[get_embedding_service] = override_embedding_service
    try:
        payload = {
            "chunks": [
                {
                    "chunk_id": "chunk-1",
                    "document_id": "doc-1",
                    "page_number": 1,
                    "chunk_index": 0,
                    "text": "alpha",
                    "char_count": 5,
                },
                {
                    "chunk_id": "chunk-2",
                    "document_id": "doc-1",
                    "page_number": 1,
                    "chunk_index": 1,
                    "text": "beta",
                    "char_count": 4,
                },
            ]
        }

        response = client.post("/api/v1/embeddings/batch", json=payload)

        assert response.status_code == 200
        data = response.json()

        assert data["model_name"] == "fake-model"
        assert data["batch_size"] == test_settings.embedding_batch_size
        assert data["total_chunks"] == 2
        assert data["vector_size"] == 2
        assert data["chunks"][0]["embedding"] == [5.0, 1.0]
        assert data["chunks"][1]["embedding"] == [4.0, 1.0]
    finally:
        app.dependency_overrides.pop(get_embedding_service, None)


def test_embeddings_batch_endpoint_rejects_empty_request(client: TestClient, test_settings: Settings) -> None:
    """An empty chunk batch should be accepted as an empty result."""
    service = EmbeddingService(
        settings=test_settings,
        model=FakeEmbeddingModel(),
        model_name="fake-model",
    )

    def override_embedding_service() -> EmbeddingService:
        return service

    app.dependency_overrides[get_embedding_service] = override_embedding_service
    try:
        response = client.post("/api/v1/embeddings/batch", json={"chunks": []})

        assert response.status_code == 200
        assert response.json()["total_chunks"] == 0
        assert response.json()["chunks"] == []
    finally:
        app.dependency_overrides.pop(get_embedding_service, None)
