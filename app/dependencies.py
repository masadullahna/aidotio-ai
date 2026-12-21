"""Shared FastAPI dependencies."""

import secrets

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

from app.config import settings


# Declared as a security scheme so the docs page shows an "Authorize" button for the X-Internal-Key header.
internal_key_header = APIKeyHeader(
    name="X-Internal-Key",
    auto_error=False,
    description="Shared secret (INTERNAL_API_KEY) that only the API gateway knows.",
)


def require_internal_key(x_internal_key: str | None = Security(internal_key_header)) -> None:
    """Reject requests that do not carry the shared secret sent by the API gateway."""
    if not secrets.compare_digest((x_internal_key or "").encode(), settings.internal_api_key.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing internal API key.")
