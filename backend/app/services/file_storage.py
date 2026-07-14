"""File storage service: handles validation and persistence of uploaded documents.

Kept separate from the API route so this logic is independently testable
and reusable (e.g., by a future CLI import tool or background job).
"""

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import UploadFile

from app.core.config import Settings
from app.exceptions import EmptyFileError, FileTooLargeError, UnsupportedFileTypeError
from app.schemas.document import DocumentUploadResponse

logger = logging.getLogger(__name__)

# PDF files always start with these exact bytes ("magic bytes").
# Checking this is far more reliable than trusting a filename extension,
# since extensions can be renamed trivially but file signatures cannot
# be faked without actually corrupting the file for real PDF readers.
PDF_MAGIC_BYTES = b"%PDF-"


class FileStorageService:
    """Validates and persists uploaded PDF documents to local disk."""

    def __init__(self, settings: Settings) -> None:
        """Initialize the service with application settings.

        Args:
            settings: Application settings, injected rather than imported
                globally — this is dependency injection. It means tests
                can pass in custom settings (e.g., a temp directory)
                without monkey-patching global state.
        """
        self._settings = settings
        self._settings.upload_dir.mkdir(parents=True, exist_ok=True)

    async def save_upload(self, upload_file: UploadFile) -> DocumentUploadResponse:
        """Validate and save an uploaded PDF file to disk.

        Args:
            upload_file: The incoming file from the FastAPI request.

        Returns:
            Metadata describing the stored file.

        Raises:
            UnsupportedFileTypeError: If the file is not a valid PDF.
            FileTooLargeError: If the file exceeds the configured size limit.
            EmptyFileError: If the file has zero bytes.
        """
        self._validate_content_type(upload_file.content_type)

        contents = await upload_file.read()
        self._validate_size(contents)
        self._validate_pdf_signature(contents)

        stored_filename = self._generate_safe_filename(upload_file.filename)
        destination = self._settings.upload_dir / stored_filename

        with destination.open("wb") as f:
            f.write(contents)

        logger.info(
            "Saved upload '%s' -> '%s' (%d bytes)",
            upload_file.filename,
            stored_filename,
            len(contents),
        )

        return DocumentUploadResponse(
            document_id=stored_filename.split("_")[0],
            original_filename=upload_file.filename or "unknown",
            stored_filename=stored_filename,
            size_bytes=len(contents),
            content_type=upload_file.content_type or "application/octet-stream",
            uploaded_at=datetime.now(timezone.utc),
        )

    def _validate_content_type(self, content_type: str | None) -> None:
        """Reject files whose declared MIME type isn't allowed."""
        if content_type not in self._settings.allowed_content_types:
            raise UnsupportedFileTypeError(
                f"Content type '{content_type}' is not supported. "
                f"Allowed types: {self._settings.allowed_content_types}"
            )

    def _validate_size(self, contents: bytes) -> None:
        """Reject empty files and files exceeding the configured size limit."""
        if len(contents) == 0:
            raise EmptyFileError("Uploaded file is empty.")

        max_bytes = self._settings.max_upload_size_mb * 1024 * 1024
        if len(contents) > max_bytes:
            raise FileTooLargeError(
                f"File exceeds maximum allowed size of {self._settings.max_upload_size_mb}MB."
            )

    def _validate_pdf_signature(self, contents: bytes) -> None:
        """Reject files that don't start with the real PDF magic bytes.

        This catches the case where someone renames a non-PDF file to
        have a .pdf extension or spoofs the Content-Type header — the
        actual byte signature cannot be faked without the file ceasing
        to be a valid, openable PDF.
        """
        if not contents.startswith(PDF_MAGIC_BYTES):
            raise UnsupportedFileTypeError(
                "File content does not match a valid PDF signature."
            )

    def _generate_safe_filename(self, original_filename: str | None) -> str:
        """Generate a collision-safe, path-traversal-safe filename.

        We never trust the client-supplied filename for constructing a
        filesystem path directly — a malicious filename like
        '../../etc/cron.d/evil' could otherwise let an attacker write
        files outside the intended upload directory.
        """
        safe_suffix = Path(original_filename or "upload.pdf").suffix or ".pdf"
        unique_id = uuid.uuid4().hex
        return f"{unique_id}{safe_suffix}"