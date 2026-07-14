"""Unit tests for the file storage service."""

import asyncio

import pytest

from app.core.config import Settings
from app.exceptions import EmptyFileError, UnsupportedFileTypeError
from app.services.file_storage import FileStorageService

VALID_PDF_BYTES = b"%PDF-1.4\n%mock pdf content for testing\n%%EOF"


class FakeUploadFile:
    """Minimal async file object used to unit test the service."""

    def __init__(self, filename: str, content_type: str, contents: bytes) -> None:
        self.filename = filename
        self.content_type = content_type
        self._contents = contents

    async def read(self) -> bytes:
        """Return the in-memory payload."""
        return self._contents


@pytest.fixture()
def storage_service(test_settings: Settings) -> FileStorageService:
    """Create a storage service backed by an isolated temp directory."""
    return FileStorageService(settings=test_settings)


def test_save_upload_persists_pdf(
    storage_service: FileStorageService,
    test_settings: Settings,
) -> None:
    """A valid PDF should be written to disk and return metadata."""
    upload_file = FakeUploadFile(
        filename="paper.pdf",
        content_type="application/pdf",
        contents=VALID_PDF_BYTES,
    )

    result = asyncio.run(storage_service.save_upload(upload_file))

    assert result.original_filename == "paper.pdf"
    assert result.content_type == "application/pdf"
    assert result.size_bytes == len(VALID_PDF_BYTES)
    assert (
        test_settings.upload_dir / result.stored_filename
    ).read_bytes() == VALID_PDF_BYTES


def test_save_upload_rejects_wrong_content_type(storage_service: FileStorageService) -> None:
    """Non-PDF uploads should be rejected before any file is written."""
    upload_file = FakeUploadFile(
        filename="notes.txt",
        content_type="text/plain",
        contents=b"plain text",
    )

    with pytest.raises(UnsupportedFileTypeError):
        asyncio.run(storage_service.save_upload(upload_file))


def test_save_upload_rejects_empty_file(storage_service: FileStorageService) -> None:
    """Empty files should be rejected."""
    upload_file = FakeUploadFile(
        filename="empty.pdf",
        content_type="application/pdf",
        contents=b"",
    )

    with pytest.raises(EmptyFileError):
        asyncio.run(storage_service.save_upload(upload_file))
