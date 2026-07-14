"""Tests for the PDF extraction endpoint."""

import io

import fitz
import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import app

client = TestClient(app)
settings = get_settings()


def _create_real_pdf_bytes(text: str = "Hello World") -> bytes:
    """Generate a minimal, valid, real PDF containing the given text.

    Using PyMuPDF to both create AND later parse test PDFs ensures our
    tests exercise genuine PDF structure, not just our earlier fake
    magic-byte placeholder from Milestone 2.
    """
    doc = fitz.open()  # new, empty PDF
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.fixture
def uploaded_document() -> str:
    """Upload a real, valid PDF and return its stored_filename."""
    pdf_bytes = _create_real_pdf_bytes("This is a test document about machine learning.")
    files = {"file": ("test.pdf", io.BytesIO(pdf_bytes), "application/pdf")}
    response = client.post("/api/v1/documents/upload", files=files)
    assert response.status_code == 201
    return response.json()["stored_filename"]


def test_extract_valid_pdf_returns_text(uploaded_document: str) -> None:
    """Extraction should return the actual text content of the PDF."""
    response = client.post(f"/api/v1/documents/{uploaded_document}/extract")

    assert response.status_code == 200
    data = response.json()
    assert data["metadata"]["page_count"] == 1
    assert len(data["pages"]) == 1
    assert "machine learning" in data["pages"][0]["text"]
    assert data["pages"][0]["page_number"] == 1


def test_extract_nonexistent_document_returns_404() -> None:
    """Requesting extraction for a document that doesn't exist should 404."""
    response = client.post("/api/v1/documents/does-not-exist.pdf/extract")
    assert response.status_code == 404


def test_extract_corrupted_pdf_returns_422(tmp_path) -> None:
    """A file that exists but isn't a valid PDF should return 422."""
    fake_stored_filename = "corrupted-test-file.pdf"
    corrupted_path = settings.upload_dir / fake_stored_filename
    corrupted_path.write_bytes(b"%PDF-1.4\nthis is not real PDF structure")

    response = client.post(f"/api/v1/documents/{fake_stored_filename}/extract")

    assert response.status_code == 422

    corrupted_path.unlink()  # cleanup