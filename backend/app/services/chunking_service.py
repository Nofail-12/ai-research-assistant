"""Text chunking service."""

import logging
import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import Settings
from app.schemas.chunk import Chunk, ChunkingResponse
from app.schemas.extraction import ExtractionResponse

logger = logging.getLogger(__name__)


class ChunkingService:
    """Split extracted document text into overlapping chunks."""

    def __init__(self, settings: Settings) -> None:
        """Initialize the service with chunking settings."""
        self._settings = settings
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    def chunk_document(self, extraction: ExtractionResponse) -> ChunkingResponse:
        """Split every page's extracted text into overlapping chunks."""
        all_chunks: list[Chunk] = []

        for page in extraction.pages:
            if page.char_count == 0:
                continue

            page_chunks = self._splitter.split_text(page.text)

            for chunk_index, chunk_text in enumerate(page_chunks):
                all_chunks.append(
                    Chunk(
                        chunk_id=uuid.uuid4().hex,
                        document_id=extraction.document_id,
                        page_number=page.page_number,
                        chunk_index=chunk_index,
                        text=chunk_text,
                        char_count=len(chunk_text),
                    )
                )

        logger.info(
            "Chunked document '%s' into %d chunks across %d pages",
            extraction.document_id,
            len(all_chunks),
            len(extraction.pages),
        )

        return ChunkingResponse(
            document_id=extraction.document_id,
            total_chunks=len(all_chunks),
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
            chunks=all_chunks,
        )
