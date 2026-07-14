"""Vector store indexing and similarity search endpoints."""

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.v1.embeddings import get_embedding_service
from app.core.config import Settings, get_settings
from app.exceptions import EmbeddingModelUnavailableError
from app.schemas.vector_store import (
    SimilaritySearchRequest,
    SimilaritySearchResponse,
    VectorIndexRequest,
    VectorIndexResponse,
)
from app.services.embedding_service import EmbeddingService
from app.services.vector_store_service import VectorStoreService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/vector-store", tags=["vector-store"])


def get_vector_store_service(
    settings: Settings = Depends(get_settings),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
) -> VectorStoreService:
    """Create a vector store service for the current request."""
    return VectorStoreService(settings=settings, embedding_service=embedding_service)


@router.post("/index", response_model=VectorIndexResponse, status_code=status.HTTP_201_CREATED)
def index_vectors(
    request: VectorIndexRequest,
    vector_store_service: VectorStoreService = Depends(get_vector_store_service),
) -> VectorIndexResponse:
    """Persist embedded chunks into the vector store."""
    return vector_store_service.index_chunks(request.chunks)


@router.post("/search", response_model=SimilaritySearchResponse, status_code=status.HTTP_200_OK)
def search_vectors(
    request: SimilaritySearchRequest,
    vector_store_service: VectorStoreService = Depends(get_vector_store_service),
) -> SimilaritySearchResponse:
    """Search the vector store using a natural-language query."""
    try:
        return vector_store_service.search(
            query=request.query,
            top_k=request.top_k,
            source_document_ids=request.source_document_ids or None,
        )
    except EmbeddingModelUnavailableError as exc:
        logger.error("Embedding model unavailable: %s", exc)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
