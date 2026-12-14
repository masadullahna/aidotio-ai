"""Indexing and question-answering endpoints."""

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.dependencies import require_internal_key
from app.rag_service import rag_service
from app.schemas import IndexResponse, QueryRequest, QueryResponse
from app.vector_service import vector_service

router = APIRouter(tags=["rag"], dependencies=[Depends(require_internal_key)])


@router.post("/index", response_model=IndexResponse)
def index_documents():
    """Seed the database from the configured documents directory."""
    count = vector_service.index_documents()
    return IndexResponse(
        status="success",
        indexed_chunks=count,
        message=f"Successfully indexed {count} document chunks into Postgres.",
    )


@router.post("/query", response_model=QueryResponse)
def query_assistant(req: QueryRequest):
    """Answer a question grounded in indexed documents with structured output."""
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    result = rag_service.query(question=req.question, top_k=req.top_k, project_id=req.project_id)
    return QueryResponse(
        question=req.question,
        answer=result["answer"],
        citations=result["citations"],
        is_refusal=result["is_refusal"],
        retrieved_passages=result["retrieved_passages"],
    )


@router.post("/query/stream")
async def stream_query_assistant(req: QueryRequest):
    """Stream grounded RAG answer token-by-token via Server-Sent Events (SSE)."""
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    return StreamingResponse(
        rag_service.stream_query(question=req.question, top_k=req.top_k, project_id=req.project_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
