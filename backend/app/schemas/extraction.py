"""Pydantic schemas for PDF extraction requests and responses."""

from pydantic import BaseModel, Field


class PageContent(BaseModel):
    """Extracted text content for a single PDF page."""

    page_number: int = Field(..., description="1-indexed page number")
    text: str = Field(..., description="Extracted plain text for this page")
    char_count: int = Field(..., description="Number of characters extracted on this page")


class DocumentMetadata(BaseModel):
    """Metadata embedded in the PDF, if present."""

    title: str | None = Field(default=None, description="PDF title metadata, if present")
    author: str | None = Field(default=None, description="PDF author metadata, if present")
    page_count: int = Field(..., description="Total number of pages in the PDF")


class ExtractionResponse(BaseModel):
    """Full result of extracting text from a stored PDF document."""

    document_id: str
    metadata: DocumentMetadata
    pages: list[PageContent]