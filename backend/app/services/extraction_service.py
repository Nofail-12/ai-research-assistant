"""PDF text extraction service.

Uses PyMuPDF (imported as `fitz`) to open stored PDF files and extract
text and metadata, organized per page. Kept separate from file storage
so each service has exactly one responsibility.
"""

import logging
from pathlib import Path

import fitz  # PyMuPDF's import name

from app.core.config import Settings
from app.exceptions import (
    CorruptedPDFError,
    DocumentNotFoundError,
    NoExtractableTextError,
)
from app.schemas.extraction import DocumentMetadata, ExtractionResponse, PageContent

logger = logging.getLogger(__name__)


class ExtractionService:
    """Extracts text and metadata from stored PDF documents."""

    def __init__(self, settings: Settings) -> None:
        """Initialize with application settings (for the upload directory path)."""
        self._settings = settings

    def extract_text(self, stored_filename: str) -> ExtractionResponse:
        """Extract per-page text and metadata from a stored PDF.

        Args:
            stored_filename: The server-generated filename (as returned
                by FileStorageService during upload), used to locate the
                file on disk.

        Returns:
            Extracted text organized by page, plus document metadata.

        Raises:
            DocumentNotFoundError: If no file exists at the expected path.
            CorruptedPDFError: If the file exists but cannot be parsed as a PDF.
            NoExtractableTextError: If the PDF has no extractable text on any page
                (likely a scanned/image-only PDF requiring OCR).
        """
        file_path = self._resolve_path(stored_filename)

        try:
            pdf_document = fitz.open(file_path)
        except fitz.FileDataError as exc:
            # Raised by PyMuPDF when the file exists but isn't a valid,
            # parseable PDF (e.g., truncated or corrupted during transfer).
            logger.error("Failed to open PDF '%s': %s", stored_filename, exc)
            raise CorruptedPDFError(
                f"File '{stored_filename}' could not be parsed as a valid PDF."
            ) from exc

        try:
            pages = self._extract_pages(pdf_document)
            metadata = self._extract_metadata(pdf_document)
        finally:
            # Always close the document to release the underlying file
            # handle, even if extraction raises partway through.
            pdf_document.close()

        if all(page.char_count == 0 for page in pages):
            logger.warning(
                "No extractable text found in '%s' — likely a scanned/image-only PDF",
                stored_filename,
            )
            raise NoExtractableTextError(
                f"Document '{stored_filename}' has no extractable text on any page. "
                "It may be a scanned image without an OCR text layer."
            )

        return ExtractionResponse(
            document_id=Path(stored_filename).stem,
            metadata=metadata,
            pages=pages,
        )

    def _resolve_path(self, stored_filename: str) -> Path:
        """Resolve and validate the on-disk path for a stored filename."""
        file_path = self._settings.upload_dir / stored_filename
        if not file_path.is_file():
            raise DocumentNotFoundError(
                f"No document found with stored filename '{stored_filename}'."
            )
        return file_path

    def _extract_pages(self, pdf_document: fitz.Document) -> list[PageContent]:
        """Extract text from every page, preserving 1-indexed page numbers.

        PyMuPDF's `page.get_text()` reconstructs reading order using
        glyph coordinates, which is why it handles multi-column academic
        papers far better than naive character-stream extraction.
        """
        pages: list[PageContent] = []
        for zero_indexed_page_number, page in enumerate(pdf_document):
            text = page.get_text().strip()
            pages.append(
                PageContent(
                    page_number=zero_indexed_page_number + 1,  # PDFs are 1-indexed for humans
                    text=text,
                    char_count=len(text),
                )
            )
        return pages

    def _extract_metadata(self, pdf_document: fitz.Document) -> DocumentMetadata:
        """Extract embedded PDF metadata, defensively handling missing fields.

        PDF metadata fields are frequently empty, wrong, or placeholder
        values in real-world documents (e.g., title="Untitled",
        author=""). We treat missing/empty strings as None rather than
        propagating meaningless placeholder text.
        """
        raw_metadata = pdf_document.metadata or {}
        title = raw_metadata.get("title") or None
        author = raw_metadata.get("author") or None

        return DocumentMetadata(
            title=title,
            author=author,
            page_count=pdf_document.page_count,
        )