"""Tests for the document chunking endpoint."""

import io

import fitz
from fastapi.testclient import TestClient

from app.core.config import Settings

LONG_TEXT = (
    "Machine learning is a subset of artificial intelligence that "
    "focuses on building systems that learn from data. "
    "Deep learning uses neural networks with many layers to model "
    "complex patterns in large datasets. "
    "Retrieval augmented generation combines search with generation "
    "to produce grounded answers. "
) * 8


def _create_multi_page_pdf() -> bytes:
    """Generate a real PDF with enough text to require chunking."""
    document = fitz.open()

    for page_number in range(2):
        page = document.new_page()
        page.insert_text(
            (72, 72),
            f"Page {page_number + 1}. {LONG_TEXT}",
            fontsize=8,
        )

    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def test_chunking_produces_chunks_with_page_numbers(
    client: TestClient,
    test_settings: Settings,
) -> None:
    """A long document should be split into chunks while keeping page references."""
    pdf_bytes = _create_multi_page_pdf()
    files = {"file": ("chunk_test.pdf", io.BytesIO(pdf_bytes), "application/pdf")}
    upload_response = client.post("/api/v1/documents/upload", files=files)
    assert upload_response.status_code == 201
    stored_filename = upload_response.json()["stored_filename"]

    response = client.post(f"/api/v1/documents/{stored_filename}/chunks")

    assert response.status_code == 200
    data = response.json()

    assert data["total_chunks"] > 1
    assert len(data["chunks"]) == data["total_chunks"]
    assert {chunk["page_number"] for chunk in data["chunks"]} == {1, 2}
    assert all(chunk["chunk_index"] >= 0 for chunk in data["chunks"])
    assert all(chunk["char_count"] > 0 for chunk in data["chunks"])
    assert data["chunk_size"] == test_settings.chunk_size
    assert data["chunk_overlap"] == test_settings.chunk_overlap


def test_chunking_overlap_is_present(
    client: TestClient,
    test_settings: Settings,
) -> None:
    """Adjacent chunks should share text when overlap is configured."""
    test_settings.chunk_size = 120
    test_settings.chunk_overlap = 30

    pdf_bytes = _create_multi_page_pdf()
    files = {"file": ("overlap_test.pdf", io.BytesIO(pdf_bytes), "application/pdf")}
    upload_response = client.post("/api/v1/documents/upload", files=files)
    assert upload_response.status_code == 201
    stored_filename = upload_response.json()["stored_filename"]

    response = client.post(f"/api/v1/documents/{stored_filename}/chunks")
    assert response.status_code == 200

    chunks = response.json()["chunks"]
    page_one_chunks = [chunk["text"] for chunk in chunks if chunk["page_number"] == 1]

    assert len(page_one_chunks) > 1

    overlap_found = any(
        page_one_chunks[index][-10:] in page_one_chunks[index + 1]
        for index in range(len(page_one_chunks) - 1)
    )
    assert overlap_found


def test_chunking_nonexistent_document_returns_404(client: TestClient) -> None:
    """Chunking a document that was never uploaded should return 404."""
    response = client.post("/api/v1/documents/does-not-exist.pdf/chunks")
    assert response.status_code == 404
