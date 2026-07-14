"""Pydantic schemas for vector indexing and similarity search."""

from pydantic import BaseModel, Field

from app.schemas.embedding import EmbeddedChunk


class VectorIndexRequest(BaseModel):
    """Request payload for indexing embedded chunks."""

    chunks: list[EmbeddedChunk] = Field(
        default_factory=list,
        description="Embedded chunks to store in the vector index",
    )


class VectorIndexResponse(BaseModel):
    """Response returned after indexing embedded chunks."""

    backend: str = Field(..., description="Vector backend used for storage")
    indexed_chunks: int = Field(..., description="Number of chunks indexed")
    total_vectors: int = Field(..., description="Total number of vectors stored")


class SimilaritySearchRequest(BaseModel):
    """Request payload for similarity search."""

    query: str = Field(..., min_length=1, description="Natural-language search query")
    top_k: int = Field(default=5, ge=1, le=50, description="Maximum number of hits to return")
    source_document_ids: list[str] = Field(
        default_factory=list,
        description="Optional document IDs to restrict the search scope",
    )


class SimilarityHit(BaseModel):
    """A single similarity search result."""

    chunk_id: str = Field(..., description="Unique chunk identifier")
    document_id: str = Field(..., description="Parent document identifier")
    page_number: int = Field(..., description="1-indexed page number")
    chunk_index: int = Field(..., description="0-indexed chunk position on the page")
    text: str = Field(..., description="Original chunk text")
    char_count: int = Field(..., description="Number of characters in the chunk")
    score: float = Field(..., description="Similarity score, higher is better")
    vector_size: int = Field(..., description="Length of the embedding vector")


class SimilaritySearchResponse(BaseModel):
    """Response returned from similarity search."""

    backend: str = Field(..., description="Vector backend used for search")
    query: str = Field(..., description="The original natural-language query")
    top_k: int = Field(..., description="Requested number of hits")
    total_hits: int = Field(..., description="Number of hits returned")
    hits: list[SimilarityHit] = Field(default_factory=list, description="Ranked search hits")
