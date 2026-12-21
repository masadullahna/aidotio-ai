"""FastAPI entry point: builds the app and includes the routers."""

from fastapi import FastAPI

from app.config import settings
from app.routers import documents, health, rag

if not settings.internal_api_key:
    raise RuntimeError("INTERNAL_API_KEY must be set so only the API gateway can call this service.")

TAGS = [
    {"name": "health", "description": "Public liveness checks. No key needed."},
    {"name": "rag", "description": "Index the sample documents and ask questions (plain JSON or an SSE stream). Answers use only the given project's documents."},
    {"name": "documents", "description": "Upload, list, re-index and delete a project's documents."},
]

app = FastAPI(
    title="aidotio-ai",
    description=(
        "AIdotIO Advanced RAG Pipeline Service: hybrid search (pgvector + BM25, RRF), "
        "grounded answers with citations, and refusal when the documents do not cover a question.\n\n"
        "Every endpoint except `/` and `/health` needs the `X-Internal-Key` header "
        "(use the **Authorize** button). Only the API gateway should call this service."
    ),
    version="0.2.0",
    openapi_tags=TAGS,
)

app.include_router(health.router)
app.include_router(rag.router)
app.include_router(documents.router)
