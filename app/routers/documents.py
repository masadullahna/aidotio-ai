"""Document management endpoints (upload, list, reindex, delete)."""

from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.config import settings
from app.dependencies import require_internal_key
from app.extractors import SUPPORTED_EXTENSIONS, ExtractionError, extract_text
from app.schemas import (
    DeleteDocumentResponse,
    DocumentListResponse,
    UploadDocumentResponse,
)
from app.vector_service import vector_service

router = APIRouter(
    prefix="/documents",
    tags=["documents"],
    dependencies=[Depends(require_internal_key)],
    responses={401: {"description": "Missing or wrong X-Internal-Key"}},
)


@router.post(
    "",
    response_model=UploadDocumentResponse,
    summary="Upload and index a document",
    responses={
        400: {"description": "No filename, unsupported type, or unreadable / empty file"},
        413: {"description": "File larger than MAX_UPLOAD_BYTES"},
    },
)
async def upload_document(file: UploadFile = File(...), project_id: UUID = Form(...)):
    """Extract text from an uploaded file, then chunk, embed and store it in Postgres under a project."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")

    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Supported: "
            + ", ".join(sorted(SUPPORTED_EXTENSIONS))
            + ".",
        )

    raw_bytes = await file.read(settings.max_upload_bytes + 1)
    if len(raw_bytes) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size is {settings.max_upload_bytes} bytes.",
        )
    safe_name = Path(file.filename).name
    try:
        content = await run_in_threadpool(extract_text, safe_name, raw_bytes)
    except ExtractionError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    chunk_count = vector_service.add_document(safe_name, content, project_id)

    return UploadDocumentResponse(
        status="success",
        filename=safe_name,
        indexed_chunks=chunk_count,
        message=f"Successfully uploaded and indexed {safe_name} ({chunk_count} chunks).",
    )


@router.post(
    "/{filename}/reindex",
    response_model=UploadDocumentResponse,
    summary="Re-index a stored document",
    responses={404: {"description": "Document not found"}, 400: {"description": "Stored document is empty"}},
)
def reindex_document(filename: str, project_id: UUID):
    """Re-chunk and re-embed a stored document, replacing its old chunks."""
    safe_name = Path(filename).name
    content = vector_service.get_document_content(safe_name, project_id)
    if content is None:
        raise HTTPException(status_code=404, detail=f"Document '{safe_name}' not found.")
    if not content.strip():
        raise HTTPException(status_code=400, detail="Stored document is empty.")

    chunk_count = vector_service.add_document(safe_name, content, project_id, force=True)

    return UploadDocumentResponse(
        status="success",
        filename=safe_name,
        indexed_chunks=chunk_count,
        message=f"Re-indexed {safe_name} ({chunk_count} chunks).",
    )


@router.get("", response_model=DocumentListResponse, summary="List a project's documents")
def list_documents(project_id: UUID):
    """List a project's indexed documents and their chunk counts."""
    return DocumentListResponse(documents=vector_service.list_documents(project_id))


@router.delete(
    "/{filename}",
    response_model=DeleteDocumentResponse,
    summary="Delete a document",
    responses={404: {"description": "Document not found"}},
)
def delete_document(filename: str, project_id: UUID):
    """Delete a project's document and its chunks from the database."""
    safe_name = Path(filename).name
    deleted_chunks = vector_service.delete_document(safe_name, project_id)

    if deleted_chunks == 0:
        raise HTTPException(status_code=404, detail=f"Document '{safe_name}' not found.")

    return DeleteDocumentResponse(
        status="success",
        filename=safe_name,
        deleted_chunks=deleted_chunks,
        message=f"Deleted {safe_name} ({deleted_chunks} chunks removed).",
    )
