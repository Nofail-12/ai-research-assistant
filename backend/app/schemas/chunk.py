"""Pydantic schemas for text chunking requests and responses."""

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A single chunk of text ready for embedding."""

    chunk_id: str = Field(..., description="Unique identifier for this chunk")
    document_id: str = Field(..., description="ID of the parent document")
    page_number: int = Field(..., description="1-indexed source page this chunk came from")
    chunk_index: int = Field(..., description="0-indexed position of this chunk within its page")
    text: str = Field(..., description="The chunk's text content")
    char_count: int = Field(..., description="Number of characters in this chunk")


class ChunkingResponse(BaseModel):
    """Full result of chunking a document's extracted text."""

    document_id: str
    total_chunks: int
    chunk_size: int
    chunk_overlap: int
    chunks: list[Chunk]