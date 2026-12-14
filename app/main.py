"""FastAPI entry point: builds the app and includes the routers."""

from fastapi import FastAPI

from app.config import settings
from app.routers import documents, health, rag

if not settings.internal_api_key:
    raise RuntimeError("INTERNAL_API_KEY must be set so only the API gateway can call this service.")

app = FastAPI(
    title="aidotio-ai",
    description="AIdotIO Advanced RAG Pipeline Service",
    version="0.2.0",
)

app.include_router(health.router)
app.include_router(rag.router)
app.include_router(documents.router)
