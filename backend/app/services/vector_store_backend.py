"""Vector store backend implementations."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Protocol

from app.core.config import Settings
from app.exceptions import VectorStoreUnavailableError
from app.schemas.embedding import EmbeddedChunk

logger = logging.getLogger(__name__)


class SearchResult(Protocol):
    """Protocol describing a similarity search result."""

    chunk: EmbeddedChunk
    score: float


class VectorStoreBackend(ABC):
    """Common interface for vector store backends."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Return the backend display name."""

    @abstractmethod
    def add_chunks(self, chunks: list[EmbeddedChunk]) -> int:
        """Store a batch of embedded chunks and return total stored vectors."""

    @abstractmethod
    def search(
        self,
        query_embedding: list[float],
        top_k: int,
        source_document_ids: list[str] | None = None,
    ) -> list[tuple[EmbeddedChunk, float]]:
        """Find the most similar stored chunks."""

    @abstractmethod
    def count(self) -> int:
        """Return the number of stored vectors."""


def _normalize(vector: list[float]) -> list[float]:
    """Normalize a vector for cosine similarity."""
    norm = sum(value * value for value in vector) ** 0.5
    if norm == 0:
        return list(vector)
    return [value / norm for value in vector]


class MemoryVectorStoreBackend(VectorStoreBackend):
    """Simple persistent memory backend used when FAISS/Chroma are unavailable."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self._store_dir = settings.vector_store_path
        self._store_dir.mkdir(parents=True, exist_ok=True)
        self._records_path = self._store_dir / "records.jsonl"
        self._records: list[dict[str, Any]] = []
        self._load()

    @property
    def backend_name(self) -> str:
        return "memory"

    def add_chunks(self, chunks: list[EmbeddedChunk]) -> int:
        for chunk in chunks:
            record = chunk.model_dump()
            record["embedding"] = _normalize(list(chunk.embedding))
            self._records = [item for item in self._records if item["chunk_id"] != chunk.chunk_id]
            self._records.append(record)
        self._persist()
        return self.count()

    def search(
        self,
        query_embedding: list[float],
        top_k: int,
        source_document_ids: list[str] | None = None,
    ) -> list[tuple[EmbeddedChunk, float]]:
        if not self._records:
            return []

        query_vector = _normalize(query_embedding)
        allowed_ids = set(source_document_ids or [])

        scored: list[tuple[EmbeddedChunk, float]] = []
        for record in self._records:
            if allowed_ids and record["document_id"] not in allowed_ids:
                continue
            embedding = list(record["embedding"])
            score = sum(a * b for a, b in zip(query_vector, embedding))
            scored.append((EmbeddedChunk(**{**record, "embedding": embedding}), score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def count(self) -> int:
        return len(self._records)

    def _persist(self) -> None:
        with self._records_path.open("w", encoding="utf-8") as handle:
            for record in self._records:
                handle.write(json.dumps(record, ensure_ascii=False))
                handle.write("\n")

    def _load(self) -> None:
        if not self._records_path.is_file():
            return

        with self._records_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                self._records.append(json.loads(line))


class FaissVectorStoreBackend(VectorStoreBackend):
    """FAISS-backed vector store for fast similarity search."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        try:
            import faiss  # type: ignore[import-not-found]
            import numpy as np
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise VectorStoreUnavailableError(
                "faiss-cpu is not installed. Install it to use the FAISS backend."
            ) from exc

        self._faiss = faiss
        self._np = np
        self._store_dir = settings.vector_store_path / "faiss"
        self._store_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self._store_dir / "index.faiss"
        self._records_path = self._store_dir / "records.jsonl"
        self._chunks: list[EmbeddedChunk] = []
        self._index = None
        self._load()

    @property
    def backend_name(self) -> str:
        return "faiss"

    def add_chunks(self, chunks: list[EmbeddedChunk]) -> int:
        if not chunks:
            return self.count()

        vectors = self._np.asarray([_normalize(list(chunk.embedding)) for chunk in chunks], dtype="float32")
        if self._index is None:
            dimension = vectors.shape[1]
            self._index = self._faiss.IndexFlatIP(dimension)

        self._index.add(vectors)
        self._chunks.extend(chunks)
        self._persist()
        return self.count()

    def search(
        self,
        query_embedding: list[float],
        top_k: int,
        source_document_ids: list[str] | None = None,
    ) -> list[tuple[EmbeddedChunk, float]]:
        if self._index is None or self.count() == 0:
            return []

        query_vector = self._np.asarray([_normalize(query_embedding)], dtype="float32")
        overfetch = min(max(top_k * self._settings.vector_search_overfetch_factor, top_k), self.count())
        scores, indices = self._index.search(query_vector, overfetch)

        allowed_ids = set(source_document_ids or [])
        results: list[tuple[EmbeddedChunk, float]] = []
        for index, score in zip(indices[0].tolist(), scores[0].tolist()):
            if index < 0:
                continue
            chunk = self._chunks[index]
            if allowed_ids and chunk.document_id not in allowed_ids:
                continue
            results.append((chunk, float(score)))
            if len(results) == top_k:
                break
        return results

    def count(self) -> int:
        return len(self._chunks)

    def _persist(self) -> None:
        if self._index is not None:
            self._faiss.write_index(self._index, str(self._index_path))

        with self._records_path.open("w", encoding="utf-8") as handle:
            for chunk in self._chunks:
                handle.write(json.dumps(chunk.model_dump(), ensure_ascii=False))
                handle.write("\n")

    def _load(self) -> None:
        if self._index_path.is_file():
            self._index = self._faiss.read_index(str(self._index_path))

        if self._records_path.is_file():
            with self._records_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    self._chunks.append(EmbeddedChunk(**json.loads(line)))


class ChromaVectorStoreBackend(VectorStoreBackend):
    """ChromaDB-backed vector store for persistent similarity search."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        try:
            import chromadb  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise VectorStoreUnavailableError(
                "chromadb is not installed. Install it to use the Chroma backend."
            ) from exc

        self._chromadb = chromadb
        self._store_dir = settings.vector_store_path / "chroma"
        self._store_dir.mkdir(parents=True, exist_ok=True)
        self._client = self._chromadb.PersistentClient(path=str(self._store_dir))
        self._collection = self._client.get_or_create_collection(
            name=settings.vector_store_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def backend_name(self) -> str:
        return "chroma"

    def add_chunks(self, chunks: list[EmbeddedChunk]) -> int:
        if not chunks:
            return self.count()

        ids = [chunk.chunk_id for chunk in chunks]
        embeddings = [_normalize(list(chunk.embedding)) for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas = [
            {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "char_count": chunk.char_count,
                "vector_size": chunk.vector_size,
            }
            for chunk in chunks
        ]

        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        return self.count()

    def search(
        self,
        query_embedding: list[float],
        top_k: int,
        source_document_ids: list[str] | None = None,
    ) -> list[tuple[EmbeddedChunk, float]]:
        if self.count() == 0:
            return []

        query_vector = _normalize(query_embedding)
        n_results = max(top_k * self._settings.vector_search_overfetch_factor, top_k)
        query_result = self._collection.query(
            query_embeddings=[query_vector],
            n_results=n_results,
            include=["metadatas", "documents", "distances", "embeddings"],
        )

        allowed_ids = set(source_document_ids or [])
        results: list[tuple[EmbeddedChunk, float]] = []
        metadatas = query_result.get("metadatas", [[]])[0]
        documents = query_result.get("documents", [[]])[0]
        distances = query_result.get("distances", [[]])[0]
        embeddings = query_result.get("embeddings", [[]])[0]

        for metadata, document, distance, embedding in zip(
            metadatas,
            documents,
            distances,
            embeddings,
            strict=False,
        ):
            if allowed_ids and metadata["document_id"] not in allowed_ids:
                continue
            chunk = EmbeddedChunk(
                chunk_id=metadata["chunk_id"],
                document_id=metadata["document_id"],
                page_number=int(metadata["page_number"]),
                chunk_index=int(metadata["chunk_index"]),
                text=document or "",
                char_count=int(metadata["char_count"]),
                embedding=[float(value) for value in embedding],
                vector_size=int(metadata["vector_size"]),
            )
            score = 1.0 - float(distance)
            results.append((chunk, score))
            if len(results) == top_k:
                break
        return results

    def count(self) -> int:
        return self._collection.count()


def create_vector_store_backend(settings: Settings) -> VectorStoreBackend:
    """Create the configured vector store backend with graceful fallback."""
    backend_name = settings.vector_store_backend.lower().strip()

    try:
        if backend_name == "faiss":
            return FaissVectorStoreBackend(settings=settings)
        if backend_name == "chroma":
            return ChromaVectorStoreBackend(settings=settings)
    except VectorStoreUnavailableError as exc:
        logger.warning("Falling back to memory vector store: %s", exc)

    return MemoryVectorStoreBackend(settings=settings)
