"""Unit tests for the embedding service."""

from collections.abc import Sequence

from app.core.config import Settings
from app.schemas.chunk import Chunk
from app.services.embedding_service import EmbeddingService


class FakeEmbeddingModel:
    """Deterministic fake encoder used for unit testing."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def encode(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int,
        show_progress_bar: bool,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
    ) -> list[list[float]]:
        """Return repeatable embeddings derived from text length."""
        self.calls.append(
            {
                "sentences": list(sentences),
                "batch_size": batch_size,
                "show_progress_bar": show_progress_bar,
                "convert_to_numpy": convert_to_numpy,
                "normalize_embeddings": normalize_embeddings,
            }
        )
        return [[float(len(text)), float(index)] for index, text in enumerate(sentences)]


def _build_chunk(
    chunk_id: str,
    document_id: str,
    page_number: int,
    chunk_index: int,
    text: str,
) -> Chunk:
    """Create a chunk instance for testing."""
    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        page_number=page_number,
        chunk_index=chunk_index,
        text=text,
        char_count=len(text),
    )


def test_embed_texts_batches_inputs_and_returns_vectors() -> None:
    """The service should batch texts and convert vectors to Python lists."""
    settings = Settings(embedding_batch_size=16, normalize_embeddings=True)
    model = FakeEmbeddingModel()
    service = EmbeddingService(settings=settings, model=model, model_name="fake-model")

    vectors = service.embed_texts(["alpha", "beta"])

    assert vectors == [[5.0, 0.0], [4.0, 1.0]]
    assert model.calls[0]["batch_size"] == 16
    assert model.calls[0]["show_progress_bar"] is False
    assert model.calls[0]["convert_to_numpy"] is True
    assert model.calls[0]["normalize_embeddings"] is True


def test_embed_chunks_preserves_chunk_metadata() -> None:
    """Chunk metadata should be preserved alongside each embedding."""
    settings = Settings(embedding_batch_size=8, normalize_embeddings=False)
    model = FakeEmbeddingModel()
    service = EmbeddingService(settings=settings, model=model, model_name="fake-model")

    chunks = [
        _build_chunk("chunk-1", "doc-1", 1, 0, "first chunk"),
        _build_chunk("chunk-2", "doc-1", 1, 1, "second chunk"),
    ]

    result = service.embed_chunks(chunks)

    assert result.model_name == "fake-model"
    assert result.batch_size == 8
    assert result.total_chunks == 2
    assert result.vector_size == 2
    assert [chunk.chunk_id for chunk in result.chunks] == ["chunk-1", "chunk-2"]
    assert result.chunks[0].embedding == [11.0, 0.0]
    assert result.chunks[1].embedding == [12.0, 1.0]
    assert result.chunks[0].page_number == 1
    assert result.chunks[1].chunk_index == 1
