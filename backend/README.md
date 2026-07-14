# AI Research Assistant Backend

Milestone 5 adds vector storage and similarity search on top of embeddings:

- FastAPI application startup
- Health check endpoint
- Secure PDF upload endpoint
- PDF text extraction endpoint
- Embedded metadata extraction
- Human-friendly page numbering
- Recursive text chunking with overlap
- Batch embeddings with Sentence Transformers
- Vector storage and similarity search
- Optional FAISS and ChromaDB backends

## Setup

1. Create and activate a virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Run the API with `uvicorn app.main:app --reload --port 8000`.

## Vector Store Backends

The app supports three backends:

- `memory` - default development backend with JSONL persistence
- `faiss` - fast approximate/similarity search backend if `faiss-cpu` is installed
- `chroma` - persistent vector database if `chromadb` is installed

If the requested backend cannot be loaded, the app falls back to `memory` and logs a warning.

## API Endpoints

- `GET /api/v1/health`
  - Returns service status, app name, and version.

- `POST /api/v1/documents/upload`
  - Accepts one multipart form field named `file`.
  - Only `application/pdf` is accepted.
  - Maximum file size is `20 MB`.
  - Files are stored under `storage/uploads/` with a generated safe filename.

- `POST /api/v1/documents/{stored_filename}/extract`
  - Extracts per-page text from a stored PDF.
  - Returns document metadata such as title, author, and page count.
  - Page numbers are returned as 1-indexed values.
  - Returns `404` if the stored file is missing.
  - Returns `422` if the PDF is corrupted or has no extractable text.

- `POST /api/v1/documents/{stored_filename}/chunks`
  - Extracts text and splits each page into overlapping chunks.
  - Each chunk retains its source page number.
  - Chunk size and overlap are controlled by settings.
  - Returns `404` if the stored file is missing.
  - Returns `422` if extraction fails.

- `POST /api/v1/embeddings/batch`
  - Accepts a batch of chunks.
  - Returns dense vectors for each chunk.
  - Uses Sentence Transformers in production.

- `POST /api/v1/vector-store/index`
  - Stores embedded chunks in the selected vector backend.

- `POST /api/v1/vector-store/search`
  - Embeds a natural-language query and searches the vector store for similar chunks.
  - Optional document filters let you restrict search to a subset of uploaded documents.

## API Docs

FastAPI generates interactive documentation automatically:

- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

## Tests

Run the backend tests from the `backend` directory:

```bash
pytest
```

Recommended test coverage for this milestone:

- health endpoint integration test
- upload endpoint integration test
- extraction endpoint integration test
- chunking endpoint integration test
- embeddings endpoint integration test
- vector store indexing/search integration test
- extraction service unit test
- chunking service unit test
- embedding service unit test
- vector store service unit test

## Folder Structure

```text
backend/
  app/
    api/v1/
      health.py
      documents.py
      extraction.py
      chunking.py
      embeddings.py
      vector_store.py
    core/
      config.py
    schemas/
      document.py
      extraction.py
      chunk.py
      embedding.py
      vector_store.py
    services/
      file_storage.py
      extraction_service.py
      chunking_service.py
      embedding_service.py
      vector_store_backend.py
      vector_store_service.py
    main.py
  tests/
    conftest.py
    test_health.py
    test_documents.py
    test_extraction.py
    test_chunking.py
    test_embeddings.py
    test_vector_store.py
    test_extraction_service.py
    test_chunking_service.py
    test_embedding_service.py
    test_vector_store_service.py
    test_file_storage.py
  storage/uploads/
  storage/vector_store/
```

## Notes

- Uploaded files are validated by MIME type and PDF magic bytes.
- The generated filename prevents path traversal and collisions.
- The extraction service caches results in memory for repeated reads of the same file.
- The chunking service uses recursive splitting to preserve coherent text boundaries.
- The embedding service loads Sentence Transformers lazily.
- The vector store service can use FAISS, ChromaDB, or a persistent memory backend.
- Later milestones will add retrieval-augmented generation on top of the vector store.
