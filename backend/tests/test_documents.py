"""Tests for the document upload endpoint."""

import io

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

VALID_PDF_BYTES = b"%PDF-1.4\n%mock pdf content for testing\n%%EOF"


def test_upload_valid_pdf_succeeds() -> None:
    """A well-formed PDF upload should succeed and return metadata."""
    files = {"file": ("sample.pdf", io.BytesIO(VALID_PDF_BYTES), "application/pdf")}
    response = client.post("/api/v1/documents/upload", files=files)

    assert response.status_code == 201
    data = response.json()
    assert data["original_filename"] == "sample.pdf"
    assert data["size_bytes"] == len(VALID_PDF_BYTES)
    assert data["content_type"] == "application/pdf"


def test_upload_rejects_non_pdf_content_type() -> None:
    """A file declared as text/plain should be rejected."""
    files = {"file": ("notes.txt", io.BytesIO(b"just some text"), "text/plain")}
    response = client.post("/api/v1/documents/upload", files=files)

    assert response.status_code == 400


def test_upload_rejects_fake_pdf_extension() -> None:
    """A file with .pdf extension but wrong magic bytes should be rejected."""
    files = {
        "file": ("fake.pdf", io.BytesIO(b"not a real pdf"), "application/pdf")
    }
    response = client.post("/api/v1/documents/upload", files=files)

    assert response.status_code == 400


def test_upload_rejects_empty_file() -> None:
    """A zero-byte file should be rejected."""
    files = {"file": ("empty.pdf", io.BytesIO(b""), "application/pdf")}
    response = client.post("/api/v1/documents/upload", files=files)

    assert response.status_code == 400