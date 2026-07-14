"""Tests for the PDF extraction endpoint."""

import io

import fitz
from fastapi.testclient import TestClient

from app.core.config import Settings


def _create_real_pdf_bytes(
    pages: list[str],
    title: str,
    author: str,
) -> bytes:
    """Create a valid PDF with metadata and one text page per entry."""
    document = fitz.open()
    document.set_metadata({"title": title, "author": author})

    for page_text in pages:
        page = document.new_page()
        page.insert_text((72, 72), page_text)

    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def test_extract_valid_pdf_returns_text_and_metadata(
    client: TestClient,
    test_settings: Settings,
) -> None:
    """Extraction should return text, metadata, and 1-indexed page numbers."""
    pdf_bytes = _create_real_pdf_bytes(
        pages=[
            "This is page one about machine learning.",
            "This is page two about retrieval augmented generation.",
        ],
        title="RAG Study Notes",
        author="Codex Student",
    )
    files = {"file": ("notes.pdf", io.BytesIO(pdf_bytes), "application/pdf")}
    upload_response = client.post("/api/v1/documents/upload", files=files)
    assert upload_response.status_code == 201
    stored_filename = upload_response.json()["stored_filename"]

    response = client.post(f"/api/v1/documents/{stored_filename}/extract")

    assert response.status_code == 200
    data = response.json()

    assert data["document_id"] == stored_filename.removesuffix(".pdf")
    assert data["metadata"]["title"] == "RAG Study Notes"
    assert data["metadata"]["author"] == "Codex Student"
    assert data["metadata"]["page_count"] == 2
    assert len(data["pages"]) == 2
    assert data["pages"][0]["page_number"] == 1
    assert data["pages"][1]["page_number"] == 2
    assert "machine learning" in data["pages"][0]["text"]
    assert "retrieval augmented generation" in data["pages"][1]["text"]

    stored_file = test_settings.upload_dir / stored_filename
    assert stored_file.is_file()


def test_extract_nonexistent_document_returns_404(client: TestClient) -> None:
    """Requesting extraction for a document that does not exist should 404."""
    response = client.post("/api/v1/documents/does-not-exist.pdf/extract")
    assert response.status_code == 404


def test_extract_corrupted_pdf_returns_422(
    client: TestClient,
    test_settings: Settings,
) -> None:
    """A file that exists but is structurally invalid should return 422."""
    fake_stored_filename = "corrupted-test-file.pdf"
    corrupted_path = test_settings.upload_dir / fake_stored_filename
    corrupted_path.parent.mkdir(parents=True, exist_ok=True)
    corrupted_path.write_bytes(b"%PDF-1.4\nthis is not real PDF structure")

    try:
        response = client.post(f"/api/v1/documents/{fake_stored_filename}/extract")

        assert response.status_code == 422
    finally:
        corrupted_path.unlink(missing_ok=True)
