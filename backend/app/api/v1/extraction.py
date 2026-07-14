"""PDF text extraction endpoint."""

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.config import Settings, get_settings
from app.exceptions import CorruptedPDFError, DocumentNotFoundError, NoExtractableTextError
from app.schemas.extraction import ExtractionResponse
from app.services.extraction_service import ExtractionService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/documents", tags=["extraction"])


def get_extraction_service(
    settings: Settings = Depends(get_settings),
) -> ExtractionService:
    """Dependency provider for ExtractionService."""
    return ExtractionService(settings=settings)


@router.post(
    "/{stored_filename}/extract",
    response_model=ExtractionResponse,
    status_code=status.HTTP_200_OK,
)
def extract_document_text(
    stored_filename: str,
    extraction_service: ExtractionService = Depends(get_extraction_service),
) -> ExtractionResponse:
    """Extract text and metadata from a previously uploaded PDF.

    Args:
        stored_filename: The server-generated filename returned by the
            upload endpoint (e.g., 'a4f9c8d7e6b5....pdf').
        extraction_service: Injected extraction service.

    Returns:
        Per-page extracted text plus document metadata.

    Raises:
        HTTPException: 404 if the document doesn't exist, 422 if the
            PDF is corrupted or has no extractable text.
    """
    try:
        return extraction_service.extract_text(stored_filename)
    except DocumentNotFoundError as exc:
        logger.warning("Extraction requested for missing document '%s'", stored_filename)
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except CorruptedPDFError as exc:
        logger.error("Corrupted PDF during extraction: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
    except NoExtractableTextError as exc:
        logger.warning("No extractable text: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc