"""Tests for the vector store API."""

from app.api.v1.embeddings import get_embedding_service
from app.core.config import Settings
from app.main import app
from app.services.vector_store_backend import MemoryVectorStoreBackend
from app.services.vector_store_service import VectorStoreService


class FakeEmbeddingService:
    """Deterministic embedding service used by the API tests."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Map a few keywords onto 2D vectors."""
        vectors: list[list[float]] = []
        for text in texts:
            normalized = text.lower().strip()
            if "cat" in normalized:
                vectors.append([1.0, 0.0])
            elif "dog" in normalized:
                vectors.append([0.0, 1.0])
            else:
                vectors.append([0.5, 0.5])
        return vectors


def test_index_then_search_returns_ranked_hits(client, test_settings: Settings) -> None:
    """The API should index embeddings and search them later."""
    embedding_service = FakeEmbeddingService()
    vector_store_service = VectorStoreService(
        settings=test_settings,
        embedding_service=embedding_service,  # duck-typed for the test
        backend=MemoryVectorStoreBackend(test_settings),
    )

    def override_embedding_service():
        return embedding_service

    from app.api.v1.vector_store import get_vector_store_service

    def override_vector_store_service() -> VectorStoreService:
        return vector_store_service

    app.dependency_overrides[get_embedding_service] = override_embedding_service
    app.dependency_overrides[get_vector_store_service] = override_vector_store_service
    try:
        index_payload = {
            "chunks": [
                {
                    "chunk_id": "chunk-1",
                    "document_id": "doc-1",
                    "page_number": 1,
                    "chunk_index": 0,
                    "text": "cat facts",
                    "char_count": 9,
                    "embedding": [1.0, 0.0],
                    "vector_size": 2,
                },
                {
                    "chunk_id": "chunk-2",
                    "document_id": "doc-2",
                    "page_number": 1,
                    "chunk_index": 0,
                    "text": "dog facts",
                    "char_count": 9,
                    "embedding": [0.0, 1.0],
                    "vector_size": 2,
                },
            ]
        }

        index_response = client.post("/api/v1/vector-store/index", json=index_payload)
        assert index_response.status_code == 201
        assert index_response.json()["indexed_chunks"] == 2

        search_response = client.post(
            "/api/v1/vector-store/search",
            json={"query": "cat", "top_k": 5, "source_document_ids": []},
        )
        assert search_response.status_code == 200
        data = search_response.json()

        assert data["backend"] == "memory"
        assert data["query"] == "cat"
        assert data["total_hits"] == 2
        assert data["hits"][0]["document_id"] == "doc-1"
        assert data["hits"][0]["score"] >= data["hits"][1]["score"]
    finally:
        app.dependency_overrides.pop(get_embedding_service, None)
        from app.api.v1.vector_store import get_vector_store_service

        app.dependency_overrides.pop(get_vector_store_service, None)


def test_vector_search_rejects_empty_query(client) -> None:
    """Empty queries should be rejected with a validation-style error."""
    response = client.post("/api/v1/vector-store/search", json={"query": "", "top_k": 5})
    assert response.status_code == 422
