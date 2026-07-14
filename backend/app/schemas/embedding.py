"""Pydantic schemas for embedding requests and responses."""

from pydantic import BaseModel, Field

from app.schemas.chunk import Chunk


class EmbeddingBatchRequest(BaseModel):
    """Request payload for batch embedding."""

    chunks: list[Chunk] = Field(
        default_factory=list,
        description="Chunks to embed in a single batch",
    )


class EmbeddedChunk(BaseModel):
    """A chunk paired with its embedding vector."""

    chunk_id: str = Field(..., description="Unique identifier for the chunk")
    document_id: str = Field(..., description="Parent document identifier")
    page_number: int = Field(..., description="1-indexed source page number")
    chunk_index: int = Field(..., description="0-indexed position within the page")
    text: str = Field(..., description="Original chunk text")
    char_count: int = Field(..., description="Number of characters in the chunk")
    embedding: list[float] = Field(..., description="Dense embedding vector")
    vector_size: int = Field(..., description="Length of the embedding vector")


class EmbeddingBatchResponse(BaseModel):
    """Response returned after embedding a batch of chunks."""

    model_name: str = Field(..., description="Embedding model used")
    batch_size: int = Field(..., description="Configured batch size used for inference")
    total_chunks: int = Field(..., description="Number of chunks embedded")
    vector_size: int = Field(..., description="Embedding dimensionality")
    chunks: list[EmbeddedChunk] = Field(
        default_factory=list,
        description="Chunks annotated with their embedding vectors",
    )
