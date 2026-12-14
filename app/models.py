"""SQLModel tables for the AI service (live in `public`, next to the NestJS tables)."""

from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, Computed, Index, UniqueConstraint, text
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.types import DateTime
from sqlmodel import Field, SQLModel

EMBEDDING_DIM = 384
AI_TABLES = {"documents", "document_chunks"}


class Document(SQLModel, table=True):
    """An uploaded file. `project_id` ties it to a project in the API's `projects` table (NULL for seeded sample docs)."""

    __tablename__ = "documents"
    __table_args__ = (
        # A filename is unique inside one project; the unscoped (NULL) documents share one namespace.
        Index(
            "uq_documents_project_filename",
            "project_id",
            "filename",
            unique=True,
            postgresql_where=text("project_id IS NOT NULL"),
        ),
        Index(
            "uq_documents_unscoped_filename",
            "filename",
            unique=True,
            postgresql_where=text("project_id IS NULL"),
        ),
    )

    id: UUID = Field(default_factory=uuid4, primary_key=True)
    project_id: UUID | None = Field(default=None, index=False)
    filename: str
    content: str
    # sha256 of `content`; lets a re-upload of identical text skip re-embedding.
    content_hash: str | None = Field(default=None)
    created_at: datetime | None = Field(
        default=None,
        sa_column=Column(DateTime(timezone=True), nullable=False, server_default=text("now()"))
    )


class DocumentChunk(SQLModel, table=True):
    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index"),
        Index(
            "document_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index("document_chunks_tsv_gin", "tsv", postgresql_using="gin"),
    )

    id: int | None = Field(default=None, primary_key=True)
    document_id: UUID = Field(foreign_key="documents.id", ondelete="CASCADE")
    # Copied from the document so retrieval can filter by project without a join.
    project_id: UUID | None = Field(default=None, index=True)
    chunk_index: int
    content: str
    chunk_metadata: dict[str, Any] = Field(
        default_factory=dict,
        sa_column=Column("metadata", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    )
    embedding: list[float] = Field(sa_column=Column(Vector(EMBEDDING_DIM), nullable=False))
    tsv: Any = Field(
        default=None,
        sa_column=Column(TSVECTOR, Computed("to_tsvector('english', content)", persisted=True)),
    )
