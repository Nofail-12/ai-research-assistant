"""Unit tests for the vector store service."""

from app.core.config import Settings
from app.schemas.embedding import EmbeddedChunk
from app.services.vector_store_backend import MemoryVectorStoreBackend
from app.services.vector_store_service import VectorStoreService


class FakeEmbeddingService:
    """Deterministic embedding service used for unit tests."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Map known words to simple 2D vectors."""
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


def _embedded_chunk(
    chunk_id: str,
    document_id: str,
    page_number: int,
    chunk_index: int,
    text: str,
    embedding: list[float],
) -> EmbeddedChunk:
    """Create an embedded chunk for testing."""
    return EmbeddedChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        page_number=page_number,
        chunk_index=chunk_index,
        text=text,
        char_count=len(text),
        embedding=embedding,
        vector_size=len(embedding),
    )


def test_index_and_search_rank_results(test_settings: Settings) -> None:
    """Indexed chunks should be searchable and ranked by similarity."""
    backend = MemoryVectorStoreBackend(test_settings)
    service = VectorStoreService(
        settings=test_settings,
        embedding_service=FakeEmbeddingService(),
        backend=backend,
    )

    service.index_chunks(
        [
            _embedded_chunk("chunk-1", "doc-1", 1, 0, "cat facts", [1.0, 0.0]),
            _embedded_chunk("chunk-2", "doc-2", 1, 0, "dog facts", [0.0, 1.0]),
        ]
    )

    result = service.search(query="cat", top_k=1)

    assert result.backend == "memory"
    assert result.total_hits == 1
    assert result.hits[0].document_id == "doc-1"
    assert result.hits[0].score > 0.9


def test_search_can_filter_by_document_id(test_settings: Settings) -> None:
    """Search results should respect document filters."""
    backend = MemoryVectorStoreBackend(test_settings)
    service = VectorStoreService(
        settings=test_settings,
        embedding_service=FakeEmbeddingService(),
        backend=backend,
    )

    service.index_chunks(
        [
            _embedded_chunk("chunk-1", "doc-1", 1, 0, "cat facts", [1.0, 0.0]),
            _embedded_chunk("chunk-2", "doc-2", 1, 0, "cat facts", [1.0, 0.0]),
        ]
    )

    result = service.search(query="cat", source_document_ids=["doc-2"])

    assert result.total_hits == 1
    assert result.hits[0].document_id == "doc-2"
