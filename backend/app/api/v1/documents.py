"""Document upload endpoint."""

import logging

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.core.config import Settings, get_settings
from app.exceptions import EmptyFileError, FileTooLargeError, UnsupportedFileTypeError
from app.schemas.document import DocumentUploadResponse
from app.services.file_storage import FileStorageService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


def get_file_storage_service(
    settings: Settings = Depends(get_settings),
) -> FileStorageService:
    """Dependency provider for FileStorageService.

    FastAPI's `Depends` mechanism calls this function automatically for
    any route that declares it as a parameter, and injects the result.
    This is dependency injection: the route doesn't construct its own
    dependencies, so tests can override this function to inject a fake
    or differently-configured service.
    """
    return FileStorageService(settings=settings)


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(..., description="PDF document to upload"),
    storage_service: FileStorageService = Depends(get_file_storage_service),
) -> DocumentUploadResponse:
    """Upload a PDF document for later processing.

    Args:
        file: The PDF file sent as multipart/form-data.
        storage_service: Injected service handling validation and storage.

    Returns:
        Metadata about the successfully stored document.

    Raises:
        HTTPException: 400 if the file is invalid (wrong type, too
            large, or empty).
    """
    try:
        return await storage_service.save_upload(file)
    except UnsupportedFileTypeError as exc:
        logger.warning("Rejected upload '%s': %s", file.filename, exc)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except FileTooLargeError as exc:
        logger.warning("Rejected upload '%s': %s", file.filename, exc)
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=str(exc)
        ) from exc
    except EmptyFileError as exc:
        logger.warning("Rejected upload '%s': %s", file.filename, exc)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
