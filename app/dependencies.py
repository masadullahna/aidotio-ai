"""Shared FastAPI dependencies."""

import secrets

from fastapi import Header, HTTPException

from app.config import settings


def require_internal_key(x_internal_key: str = Header(default="")) -> None:
    """Reject requests that do not carry the shared secret sent by the API gateway."""
    if not secrets.compare_digest(x_internal_key.encode(), settings.internal_api_key.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing internal API key.")
