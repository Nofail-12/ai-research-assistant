# AI Research Assistant — Backend

## Setup
1. `python -m venv venv && source venv/bin/activate`
2. `pip install -r requirements.txt`
3. `cp .env.example .env`
4. `uvicorn app.main:app --reload --port 8000`

## Endpoints
- `GET /api/v1/health` — service health check
- `GET /docs` — interactive API documentation
- `POST /api/v1/documents/upload` — upload a PDF document (multipart/form-data, field name: `file`)
  - Max size: 20MB
  - Accepted type: `application/pdf` only
- `POST /api/v1/documents/{stored_filename}/extract` — extract text and metadata from a previously uploaded PDF
  - Returns per-page text, character counts, and document metadata (title/author/page count)
  - 404 if document not found, 422 if PDF is corrupted or has no extractable text