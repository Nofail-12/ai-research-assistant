"""PDF text extraction service."""

import logging
from pathlib import Path

import fitz

from app.core.config import Settings
from app.exceptions import CorruptedPDFError, DocumentNotFoundError, NoExtractableTextError
from app.schemas.extraction import DocumentMetadata, ExtractionResponse, PageContent

logger = logging.getLogger(__name__)


class ExtractionService:
    """Extract text and metadata from stored PDF documents."""

    def __init__(self, settings: Settings) -> None:
        """Initialize the service with application settings."""
        self._settings = settings
        self._cache: dict[str, ExtractionResponse] = {}

    def extract_text(self, stored_filename: str) -> ExtractionResponse:
        """Extract per-page text and metadata from a stored PDF."""
        if stored_filename in self._cache:
            logger.debug("Cache hit for '%s' - skipping re-extraction", stored_filename)
            return self._cache[stored_filename]

        file_path = self._resolve_path(stored_filename)

        try:
            pdf_document = fitz.open(file_path)
        except fitz.FileDataError as exc:
            logger.error("Failed to open PDF '%s': %s", stored_filename, exc)
            raise CorruptedPDFError(
                f"File '{stored_filename}' could not be parsed as a valid PDF."
            ) from exc

        try:
            pages = self._extract_pages(pdf_document)
            metadata = self._extract_metadata(pdf_document)
        finally:
            pdf_document.close()

        if all(page.char_count == 0 for page in pages):
            raise NoExtractableTextError(
                f"Document '{stored_filename}' has no extractable text on any page. "
                "It may be a scanned image without an OCR text layer."
            )

        result = ExtractionResponse(
            document_id=Path(stored_filename).stem,
            metadata=metadata,
            pages=pages,
        )
        self._cache[stored_filename] = result
        return result

    def _resolve_path(self, stored_filename: str) -> Path:
        """Resolve and validate the on-disk path for a stored filename."""
        upload_dir = self._settings.upload_dir.resolve()
        file_path = (upload_dir / stored_filename).resolve()

        if not file_path.is_file() or not file_path.is_relative_to(upload_dir):
            raise DocumentNotFoundError(
                f"No document found with stored filename '{stored_filename}'."
            )
        return file_path

    def _extract_pages(self, pdf_document: fitz.Document) -> list[PageContent]:
        """Extract text from every page while preserving human page numbers."""
        pages: list[PageContent] = []
        for zero_indexed_page_number, page in enumerate(pdf_document):
            text = page.get_text().strip()
            pages.append(
                PageContent(
                    page_number=zero_indexed_page_number + 1,
                    text=text,
                    char_count=len(text),
                )
            )
        return pages

    def _extract_metadata(self, pdf_document: fitz.Document) -> DocumentMetadata:
        """Extract embedded PDF metadata, treating blanks as missing values."""
        raw_metadata = pdf_document.metadata or {}
        title = raw_metadata.get("title") or None
        author = raw_metadata.get("author") or None

        return DocumentMetadata(
            title=title,
            author=author,
            page_count=pdf_document.page_count,
        )
