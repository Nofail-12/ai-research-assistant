"""High-level vector store service."""

import logging

from app.core.config import Settings
from app.schemas.embedding import EmbeddedChunk
from app.schemas.vector_store import (
    SimilarityHit,
    SimilaritySearchResponse,
    VectorIndexResponse,
)
from app.services.embedding_service import EmbeddingService
from app.services.vector_store_backend import VectorStoreBackend, create_vector_store_backend

logger = logging.getLogger(__name__)


class VectorStoreService:
    """Coordinate embedding queries and vector storage/search."""

    def __init__(
        self,
        settings: Settings,
        embedding_service: EmbeddingService,
        backend: VectorStoreBackend | None = None,
    ) -> None:
        """Initialize the service with an embedding model and backend."""
        self._settings = settings
        self._embedding_service = embedding_service
        self._backend = backend or create_vector_store_backend(settings)

    @property
    def backend_name(self) -> str:
        """Return the active backend name."""
        return self._backend.backend_name

    def index_chunks(self, chunks: list[EmbeddedChunk]) -> VectorIndexResponse:
        """Persist a batch of embedded chunks into the vector store."""
        indexed_chunks = self._backend.add_chunks(chunks)
        logger.info(
            "Indexed %d chunks into %s vector store (total=%d)",
            len(chunks),
            self.backend_name,
            indexed_chunks,
        )
        return VectorIndexResponse(
            backend=self.backend_name,
            indexed_chunks=len(chunks),
            total_vectors=indexed_chunks,
        )

    def search(
        self,
        query: str,
        top_k: int | None = None,
        source_document_ids: list[str] | None = None,
    ) -> SimilaritySearchResponse:
        """Search the vector store using a natural-language query."""
        query = query.strip()
        if not query:
            raise ValueError("Search query cannot be empty.")

        top_k = top_k or self._settings.vector_top_k
        query_vectors = self._embedding_service.embed_texts([query])
        if not query_vectors:
            return SimilaritySearchResponse(
                backend=self.backend_name,
                query=query,
                top_k=top_k,
                total_hits=0,
                hits=[],
            )

        results = self._backend.search(
            query_embedding=query_vectors[0],
            top_k=top_k,
            source_document_ids=source_document_ids,
        )

        hits = [
            SimilarityHit(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                char_count=chunk.char_count,
                score=score,
                vector_size=chunk.vector_size,
            )
            for chunk, score in results
        ]

        logger.info(
            "Search query '%s' returned %d hits from %s",
            query,
            len(hits),
            self.backend_name,
        )

        return SimilaritySearchResponse(
            backend=self.backend_name,
            query=query,
            top_k=top_k,
            total_hits=len(hits),
            hits=hits,
        )
