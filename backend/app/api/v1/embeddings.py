"""Batch embedding endpoint for extracted chunks."""

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.config import Settings, get_settings
from app.exceptions import EmbeddingModelUnavailableError
from app.schemas.embedding import EmbeddingBatchRequest, EmbeddingBatchResponse
from app.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/embeddings", tags=["embeddings"])


def get_embedding_service(
    settings: Settings = Depends(get_settings),
) -> EmbeddingService:
    """Create an embedding service instance for the current request."""
    return EmbeddingService(settings=settings)


@router.post("/batch", response_model=EmbeddingBatchResponse, status_code=status.HTTP_200_OK)
def embed_chunks(
    request: EmbeddingBatchRequest,
    embedding_service: EmbeddingService = Depends(get_embedding_service),
) -> EmbeddingBatchResponse:
    """Generate dense embeddings for a batch of chunks."""
    try:
        return embedding_service.embed_chunks(request.chunks)
    except EmbeddingModelUnavailableError as exc:
        logger.error("Embedding model unavailable: %s", exc)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
