"""Pydantic schemas for document upload requests and responses."""

from datetime import datetime

from pydantic import BaseModel, Field


class DocumentUploadResponse(BaseModel):
    """Response returned after a successful document upload."""

    document_id: str = Field(..., description="Server-generated unique ID for this document")
    original_filename: str = Field(..., description="The filename as provided by the client")
    stored_filename: str = Field(..., description="The safe, server-generated filename on disk")
    size_bytes: int = Field(..., description="Size of the uploaded file in bytes")
    content_type: str = Field(..., description="MIME type of the uploaded file")
    uploaded_at: datetime = Field(..., description="UTC timestamp of when the upload was processed")