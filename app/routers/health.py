"""Public health endpoints (no internal key required)."""

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/", summary="Service info")
def read_root():
    """Return service health metadata."""
    return {
        "service": "aidotio-ai",
        "status": "healthy",
        "message": "AI RAG Service is running",
    }


@router.get("/health", summary="Health check")
def health_check():
    """Health check endpoint for downstream monitoring."""
    return {"status": "ok"}
