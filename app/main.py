"""FastAPI entry point exposing indexing, querying and document management endpoints."""

import secrets
from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile, File
from fastapi.responses import StreamingResponse
from pathlib import Path
from aidotio_ai.config import settings
from aidotio_ai.indexer import split_text_into_chunks
from aidotio_ai.vector_service import vector_service
from aidotio_ai.rag_service import rag_service
from aidotio_ai.schemas import (
    IndexResponse,
    QueryRequest,
    QueryResponse,
    UploadDocumentResponse,
    DocumentListResponse,
    DeleteDocumentResponse,
)

if not settings.internal_api_key:
    raise RuntimeError("INTERNAL_API_KEY must be set so only the API gateway can call this service.")

PUBLIC_PATHS = {"/", "/health"}


def require_internal_key(request: Request) -> None:
    """Reject requests that do not carry the shared secret sent by the API gateway."""
    if request.url.path in PUBLIC_PATHS:
        return
    supplied = request.headers.get("x-internal-key", "")
    if not secrets.compare_digest(supplied.encode(), settings.internal_api_key.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing internal API key.")


app = FastAPI(
    title="aidotio-ai",
    description="AIdotIO Advanced RAG Pipeline Service",
    version="0.2.0",
    dependencies=[Depends(require_internal_key)],
)


@app.get("/")
def read_root():
    """Return service health metadata."""
    return {
        "service": "aidotio-ai",
        "status": "healthy",
        "message": "AI RAG Service is running",
    }


@app.get("/health")
def health_check():
    """Health check endpoint for downstream monitoring."""
    return {"status": "ok"}


@app.post("/index", response_model=IndexResponse)
def index_documents():
    """Re-index the configured documents directory into ChromaDB."""
    count = vector_service.index_documents()
    return IndexResponse(
        status="success",
        indexed_chunks=count,
        message=f"Successfully indexed {count} document chunks into ChromaDB.",
    )


@app.post("/query", response_model=QueryResponse)
def query_assistant(req: QueryRequest):
    """Answer a question grounded in indexed documents with structured output."""
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    result = rag_service.query(question=req.question, top_k=req.top_k)
    return QueryResponse(
        question=req.question,
        answer=result["answer"],
        citations=result["citations"],
        is_refusal=result["is_refusal"],
        retrieved_passages=result["retrieved_passages"],
    )


@app.post("/query/stream")
async def stream_query_assistant(req: QueryRequest):
    """Stream grounded RAG answer token-by-token via Server-Sent Events (SSE)."""
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    return StreamingResponse(
        rag_service.stream_query(question=req.question, top_k=req.top_k),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/documents/upload", response_model=UploadDocumentResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload, chunk, and immediately index a .md or .txt document into ChromaDB."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")

    ext = Path(file.filename).suffix.lower()
    if ext not in [".md", ".txt"]:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Currently .md and .txt files are supported.",
        )

    raw_bytes = await file.read(settings.max_upload_bytes + 1)
    if len(raw_bytes) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size is {settings.max_upload_bytes} bytes.",
        )
    try:
        content = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="File must be UTF-8 encoded text.")

    if not content.strip():
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    docs_dir = Path(settings.docs_directory)
    docs_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename).name
    target_path = docs_dir / safe_name
    target_path.write_text(content, encoding="utf-8")

    chunks = split_text_into_chunks(content, source_name=safe_name)
    chunk_count = vector_service.add_document_chunks(safe_name, chunks)

    return UploadDocumentResponse(
        status="success",
        filename=safe_name,
        indexed_chunks=chunk_count,
        message=f"Successfully uploaded and indexed {safe_name} ({chunk_count} chunks).",
    )


@app.post("/documents/{filename}/reindex", response_model=UploadDocumentResponse)
def reindex_document(filename: str):
    """Re-chunk and re-index a document already stored on disk, replacing its old chunks."""
    safe_name = Path(filename).name
    target_path = Path(settings.docs_directory) / safe_name
    if not target_path.is_file():
        raise HTTPException(status_code=404, detail=f"Document '{safe_name}' not found.")

    content = target_path.read_text(encoding="utf-8")
    if not content.strip():
        raise HTTPException(status_code=400, detail="Stored document is empty.")

    chunks = split_text_into_chunks(content, source_name=safe_name)
    chunk_count = vector_service.add_document_chunks(safe_name, chunks)

    return UploadDocumentResponse(
        status="success",
        filename=safe_name,
        indexed_chunks=chunk_count,
        message=f"Re-indexed {safe_name} ({chunk_count} chunks).",
    )


@app.get("/documents", response_model=DocumentListResponse)
def list_documents():
    """List all currently indexed documents and their chunk counts."""
    docs = vector_service.list_documents()
    return DocumentListResponse(documents=docs)


@app.delete("/documents/{filename}", response_model=DeleteDocumentResponse)
def delete_document(filename: str):
    """Delete a document from both ChromaDB and local storage."""
    safe_name = Path(filename).name
    deleted_chunks = vector_service.delete_document(safe_name)

    target_path = Path(settings.docs_directory) / safe_name
    if target_path.exists() and target_path.is_file():
        target_path.unlink()

    if deleted_chunks == 0:
        raise HTTPException(status_code=404, detail=f"Document '{safe_name}' not found.")

    return DeleteDocumentResponse(
        status="success",
        filename=safe_name,
        deleted_chunks=deleted_chunks,
        message=f"Deleted {safe_name} ({deleted_chunks} chunks removed).",
    )
