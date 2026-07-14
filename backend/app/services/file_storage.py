"""File storage service for uploaded PDF documents."""

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import UploadFile

from app.core.config import Settings
from app.exceptions import EmptyFileError, FileTooLargeError, UnsupportedFileTypeError
from app.schemas.document import DocumentUploadResponse

logger = logging.getLogger(__name__)

PDF_MAGIC_BYTES = b"%PDF-"


class FileStorageService:
    """Validate and persist uploaded PDF documents to local disk."""

    def __init__(self, settings: Settings) -> None:
        """Initialize the service with application settings."""
        self._settings = settings
        self._settings.upload_dir.mkdir(parents=True, exist_ok=True)

    async def save_upload(self, upload_file: UploadFile) -> DocumentUploadResponse:
        """Validate and save an uploaded PDF file to disk."""
        self._validate_content_type(upload_file.content_type)

        contents = await upload_file.read()
        self._validate_size(contents)
        self._validate_pdf_signature(contents)

        stored_filename = self._generate_safe_filename(upload_file.filename)
        destination = self._settings.upload_dir / stored_filename
        destination.write_bytes(contents)

        logger.info(
            "Saved upload '%s' -> '%s' (%d bytes)",
            upload_file.filename,
            stored_filename,
            len(contents),
        )

        return DocumentUploadResponse(
            document_id=Path(stored_filename).stem,
            original_filename=upload_file.filename or "unknown",
            stored_filename=stored_filename,
            size_bytes=len(contents),
            content_type=upload_file.content_type or "application/octet-stream",
            uploaded_at=datetime.now(timezone.utc),
        )

    def _validate_content_type(self, content_type: str | None) -> None:
        """Reject files whose declared MIME type is not allowed."""
        if content_type not in self._settings.allowed_content_types:
            raise UnsupportedFileTypeError(
                f"Content type '{content_type}' is not supported. "
                f"Allowed types: {self._settings.allowed_content_types}"
            )

    def _validate_size(self, contents: bytes) -> None:
        """Reject empty files and files over the configured size limit."""
        if len(contents) == 0:
            raise EmptyFileError("Uploaded file is empty.")

        max_bytes = self._settings.max_upload_size_mb * 1024 * 1024
        if len(contents) > max_bytes:
            raise FileTooLargeError(
                f"File exceeds maximum allowed size of {self._settings.max_upload_size_mb}MB."
            )

    def _validate_pdf_signature(self, contents: bytes) -> None:
        """Reject files that do not start with the PDF magic bytes."""
        if not contents.startswith(PDF_MAGIC_BYTES):
            raise UnsupportedFileTypeError(
                "File content does not match a valid PDF signature."
            )

    def _generate_safe_filename(self, original_filename: str | None) -> str:
        """Generate a collision-safe, path-traversal-safe filename."""
        safe_suffix = Path(original_filename or "upload.pdf").suffix or ".pdf"
        unique_id = uuid.uuid4().hex
        return f"{unique_id}{safe_suffix}"
