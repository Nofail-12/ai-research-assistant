"""Document chunking endpoint.

Ties extraction and chunking together: given a stored document, extract
its text, then split it into embeddable chunks.
"""

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.config import Settings, get_settings
from app.exceptions import CorruptedPDFError, DocumentNotFoundError, NoExtractableTextError
from app.schemas.chunk import ChunkingResponse
from app.services.chunking_service import ChunkingService
from app.services.extraction_service import ExtractionService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/documents", tags=["chunking"])


def get_chunking_service(
    settings: Settings = Depends(get_settings),
) -> ChunkingService:
    """Create a chunking service instance for the current request."""
    return ChunkingService(settings=settings)


def get_extraction_service(
    settings: Settings = Depends(get_settings),
) -> ExtractionService:
    """Create an extraction service instance for the current request."""
    return ExtractionService(settings=settings)


@router.post(
    "/{stored_filename}/chunks",
    response_model=ChunkingResponse,
    status_code=status.HTTP_200_OK,
)
def get_document_chunks(
    stored_filename: str,
    extraction_service: ExtractionService = Depends(get_extraction_service),
    chunking_service: ChunkingService = Depends(get_chunking_service),
) -> ChunkingResponse:
    """Extract and chunk a previously uploaded PDF document."""
    try:
        extraction = extraction_service.extract_text(stored_filename)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except CorruptedPDFError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except NoExtractableTextError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    return chunking_service.chunk_document(extraction)
