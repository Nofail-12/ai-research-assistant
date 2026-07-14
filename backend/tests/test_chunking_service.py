"""Unit tests for the chunking service."""

from app.core.config import Settings
from app.schemas.extraction import DocumentMetadata, ExtractionResponse, PageContent
from app.services.chunking_service import ChunkingService


def test_chunk_document_preserves_page_numbers_and_overlap() -> None:
    """The service should create overlapping chunks with stable page metadata."""
    settings = Settings(chunk_size=40, chunk_overlap=10)
    service = ChunkingService(settings=settings)

    extraction = ExtractionResponse(
        document_id="doc-1",
        metadata=DocumentMetadata(title="Notes", author="Student", page_count=1),
        pages=[
            PageContent(
                page_number=1,
                text="abcdefghij" * 8,
                char_count=80,
            )
        ],
    )

    result = service.chunk_document(extraction)

    assert result.document_id == "doc-1"
    assert result.chunk_size == 40
    assert result.chunk_overlap == 10
    assert result.total_chunks > 1
    assert all(chunk.page_number == 1 for chunk in result.chunks)
    assert all(chunk.document_id == "doc-1" for chunk in result.chunks)

    overlap_found = any(
        result.chunks[index].text[-10:] in result.chunks[index + 1].text
        for index in range(len(result.chunks) - 1)
    )
    assert overlap_found


def test_chunk_document_skips_blank_pages() -> None:
    """Blank pages should not produce empty chunks."""
    settings = Settings(chunk_size=40, chunk_overlap=10)
    service = ChunkingService(settings=settings)

    extraction = ExtractionResponse(
        document_id="doc-2",
        metadata=DocumentMetadata(title=None, author=None, page_count=2),
        pages=[
            PageContent(page_number=1, text="", char_count=0),
            PageContent(page_number=2, text="abcdefghij" * 4, char_count=40),
        ],
    )

    result = service.chunk_document(extraction)

    assert result.total_chunks >= 1
    assert {chunk.page_number for chunk in result.chunks} == {2}
