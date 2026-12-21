"""Pydantic models shared by the API, retrieval and RAG layers."""

from typing import List, Optional
from uuid import UUID
from pydantic import BaseModel, Field


class ChunkMetadata(BaseModel):
    """Metadata attached to each indexed document chunk."""

    source: str = Field(..., description="Original filename of the document")
    section: str = Field("General", description="Markdown section header")


class DocumentChunk(BaseModel):
    """Represents a single chunked segment of a source document."""

    content: str = Field(..., description="Text content of the chunk")
    metadata: ChunkMetadata


class RetrievedPassage(BaseModel):
    """Represents a retrieved and RRF re-ranked passage from Postgres."""

    content: str
    metadata: ChunkMetadata
    score: Optional[float] = Field(None, description="Vector distance score")
    rrf_score: Optional[float] = Field(None, description="Reciprocal Rank Fusion score")


class RagAnswerSchema(BaseModel):
    """Structured LLM output schema for non-streaming RAG queries."""

    answer: str = Field(..., description="Grounded answer based strictly on context")
    citations: List[str] = Field(
        default_factory=list,
        description="List of cited sources in 'Source: <file>, Section: <section>' format",
    )
    is_refusal: bool = Field(
        False,
        description="True if the context lacked sufficient information to answer",
    )


class StreamMetaEvent(BaseModel):
    """SSE metadata event emitted before token streaming begins."""

    type: str = "meta"
    citations: List[str]
    retrieved_passages: List[RetrievedPassage]


class StreamTokenEvent(BaseModel):
    """SSE token event emitted for each streamed LLM token."""

    type: str = "token"
    token: str


class StreamErrorEvent(BaseModel):
    """SSE event sent when the LLM fails (timeout, rate limit) after the stream has started."""

    type: str = "error"
    message: str


class IndexResponse(BaseModel):
    """Response returned after indexing documents into Postgres."""

    status: str
    indexed_chunks: int
    message: str


class QueryRequest(BaseModel):
    """Request body for asking a question to the RAG assistant."""

    question: str = Field(..., description="User question to ask the RAG assistant")
    project_id: UUID = Field(..., description="Project whose documents the answer may use")
    top_k: int = Field(3, ge=1, description="Number of relevant document chunks to retrieve")

    model_config = {
        "json_schema_extra": {
            "example": {
                "question": "How many days of paid leave do employees get?",
                "project_id": "c8b21111-2222-4444-8888-abcdef123456",
                "top_k": 3,
            }
        }
    }


class QueryResponse(BaseModel):
    """Response returned by the non-streaming /query endpoint."""

    question: str
    answer: str
    citations: List[str]
    is_refusal: bool = False
    retrieved_passages: List[RetrievedPassage]


class UploadDocumentResponse(BaseModel):
    """Response returned after uploading and indexing a single document."""

    status: str
    filename: str
    indexed_chunks: int
    message: str


class DocumentInfo(BaseModel):
    """Summary of an indexed document in Postgres."""

    filename: str
    chunks: int


class DocumentListResponse(BaseModel):
    """Response listing all indexed documents."""

    documents: List[DocumentInfo]


class DeleteDocumentResponse(BaseModel):
    """Response returned after deleting a document from Postgres and disk."""

    status: str
    filename: str
    deleted_chunks: int
    message: str
