"""Unit tests for the PDF extraction service."""

import fitz
import pytest

from app.core.config import Settings
from app.exceptions import DocumentNotFoundError, NoExtractableTextError
from app.services.extraction_service import ExtractionService


def _create_pdf_bytes(
    pages: list[str],
    title: str = "Research Notes",
    author: str = "Student",
) -> bytes:
    """Create a valid PDF with metadata and the supplied page texts."""
    document = fitz.open()
    document.set_metadata({"title": title, "author": author})

    for page_text in pages:
        page = document.new_page()
        page.insert_text((72, 72), page_text)

    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def test_extract_text_returns_metadata_and_page_numbers(
    test_settings: Settings,
) -> None:
    """The service should extract page text and embedded metadata."""
    stored_filename = "sample.pdf"
    pdf_path = test_settings.upload_dir / stored_filename
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.write_bytes(
        _create_pdf_bytes(
            pages=[
                "Page one talks about embeddings.",
                "Page two talks about retrievers.",
            ],
        )
    )

    service = ExtractionService(settings=test_settings)
    result = service.extract_text(stored_filename)

    assert result.document_id == "sample"
    assert result.metadata.title == "Research Notes"
    assert result.metadata.author == "Student"
    assert result.metadata.page_count == 2
    assert [page.page_number for page in result.pages] == [1, 2]
    assert "embeddings" in result.pages[0].text
    assert "retrievers" in result.pages[1].text

    cached_result = service.extract_text(stored_filename)
    assert cached_result is result


def test_extract_text_rejects_blank_pdf(
    test_settings: Settings,
) -> None:
    """A PDF with no extractable text should raise a clear error."""
    stored_filename = "blank.pdf"
    pdf_path = test_settings.upload_dir / stored_filename
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    document = fitz.open()
    document.new_page()
    pdf_path.write_bytes(document.tobytes())
    document.close()

    service = ExtractionService(settings=test_settings)

    with pytest.raises(NoExtractableTextError):
        service.extract_text(stored_filename)


def test_extract_text_rejects_path_traversal(
    test_settings: Settings,
) -> None:
    """The service must not allow path traversal outside the upload directory."""
    outside_file = test_settings.upload_dir.parent / "evil.pdf"
    outside_file.parent.mkdir(parents=True, exist_ok=True)
    outside_file.write_bytes(_create_pdf_bytes(["Outside the upload directory."]))

    service = ExtractionService(settings=test_settings)

    with pytest.raises(DocumentNotFoundError):
        service.extract_text("..\\evil.pdf")
