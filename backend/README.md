# AI Research Assistant — Backend

## Setup
1. `python -m venv venv && source venv/bin/activate`
2. `pip install -r requirements.txt`
3. `cp .env.example .env`
4. `uvicorn app.main:app --reload --port 8000`

## Endpoints
- `GET /api/v1/health` — service health check
- `GET /docs` — interactive API documentation