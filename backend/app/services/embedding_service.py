"""Embedding service built on top of Sentence Transformers."""

import logging
from collections.abc import Sequence
from typing import Protocol, Any

from app.core.config import Settings
from app.exceptions import EmbeddingModelUnavailableError
from app.schemas.chunk import Chunk
from app.schemas.embedding import EmbeddedChunk, EmbeddingBatchResponse

logger = logging.getLogger(__name__)


class EmbeddingModel(Protocol):
    """Protocol for embedding backends."""

    def encode(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int,
        show_progress_bar: bool,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
    ) -> Any:
        """Encode text into dense vectors."""


class EmbeddingService:
    """Generate dense text embeddings for chunks."""

    def __init__(
        self,
        settings: Settings,
        model: EmbeddingModel | None = None,
        model_name: str | None = None,
    ) -> None:
        """Initialize the service with settings and an optional model."""
        self._settings = settings
        self._model = model
        self._model_name = model_name or settings.embedding_model_name

    @property
    def model_name(self) -> str:
        """Return the embedding model name."""
        return self._model_name

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of texts in batches."""
        if not texts:
            return []

        model = self._load_model()
        raw_embeddings = model.encode(
            list(texts),
            batch_size=self._settings.embedding_batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=self._settings.normalize_embeddings,
        )
        return self._to_python_vectors(raw_embeddings)

    def embed_chunks(self, chunks: Sequence[Chunk]) -> EmbeddingBatchResponse:
        """Embed chunk objects and return them with their vectors."""
        chunk_list = list(chunks)
        vectors = self.embed_texts([chunk.text for chunk in chunk_list])
        vector_size = len(vectors[0]) if vectors else 0

        embedded_chunks = [
            EmbeddedChunk(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                char_count=chunk.char_count,
                embedding=vector,
                vector_size=len(vector),
            )
            for chunk, vector in zip(chunk_list, vectors, strict=True)
        ]

        logger.info(
            "Embedded %d chunks with model '%s' (dimension=%d)",
            len(embedded_chunks),
            self.model_name,
            vector_size,
        )

        return EmbeddingBatchResponse(
            model_name=self.model_name,
            batch_size=self._settings.embedding_batch_size,
            total_chunks=len(embedded_chunks),
            vector_size=vector_size,
            chunks=embedded_chunks,
        )

    def _load_model(self) -> EmbeddingModel:
        """Load the embedding model lazily."""
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingModelUnavailableError(
                "sentence-transformers is not installed. Install the dependency to enable embeddings."
            ) from exc

        self._model = SentenceTransformer(self._model_name)
        return self._model

    def _to_python_vectors(self, raw_embeddings: Any) -> list[list[float]]:
        """Convert model output into a JSON-serializable list of vectors."""
        if hasattr(raw_embeddings, "tolist"):
            vectors = raw_embeddings.tolist()
        else:
            vectors = list(raw_embeddings)

        if not vectors:
            return []

        if isinstance(vectors[0], (float, int)):
            return [list(float(value) for value in vectors)]

        return [
            [float(value) for value in vector]
            for vector in vectors
        ]
