"""Postgres-backed hybrid retriever (pgvector dense search + full-text search fused with RRF)."""

import hashlib
import re
from pathlib import Path
from typing import Dict, List, Optional
from uuid import UUID

from sqlalchemy import delete, func, text
from sqlmodel import select

from app import models
from app.config import settings
from app.db import get_session
from app.embedding_service import embedding_service
from app.indexer import CHUNKER_VERSION, DEFAULT_CHUNK_SIZE, load_documents_from_dir, split_text_into_chunks
from app.schemas import (
    ChunkMetadata,
    DocumentChunk,
    DocumentInfo,
    RetrievedPassage,
)

RRF_K = 60
WORD_PATTERN = re.compile(r"[A-Za-z0-9_]+")


INSERT_BATCH = 200


class VectorService:
    """
    Hybrid store and retriever on Neon: dense cosine search (pgvector HNSW) and
    keyword search (tsvector + GIN) are ranked independently, then fused with
    Reciprocal Rank Fusion (RRF).
    """

    def count(self) -> int:
        """Total number of indexed chunks."""
        with get_session() as session:
            return session.exec(select(func.count()).select_from(models.DocumentChunk)).one()

    @staticmethod
    def _scope(column, project_id: Optional[UUID]):
        """SQL condition matching one project; `None` selects the unscoped (seeded) documents."""
        return column.is_(None) if project_id is None else column == project_id

    def _find_document(self, session, filename: str, project_id: Optional[UUID]):
        """Id and content hash of the document with this filename in the project, or None (never loads `content`)."""
        return session.exec(
            select(models.Document.id, models.Document.content_hash).where(
                models.Document.filename == filename,
                self._scope(models.Document.project_id, project_id),
            )
        ).first()

    @staticmethod
    def _hash(content: str) -> str:
        """Hash of the text plus the chunker version, chunk size and embedding model, so changing any of them re-indexes."""
        model = getattr(embedding_service, "MODEL_NAME", "unknown")
        fingerprint = f"{CHUNKER_VERSION}|{DEFAULT_CHUNK_SIZE}|{model}|"
        return hashlib.sha256(fingerprint.encode("utf-8") + content.encode("utf-8")).hexdigest()

    def _replace_document(
        self,
        session,
        filename: str,
        content: str,
        chunks: List[DocumentChunk],
        project_id: Optional[UUID] = None,
        force: bool = False,
    ) -> int:
        """
        Store the original file and its embedded chunks, replacing any previous version in the same project.
        If the stored copy has the same content hash, nothing is re-embedded (unless `force`).
        """
        content_hash = self._hash(content)
        old = self._find_document(session, filename, project_id)
        if old is not None:
            old_id, old_hash = old
            if not force and old_hash == content_hash:
                existing = session.exec(
                    select(func.count()).select_from(models.DocumentChunk).where(models.DocumentChunk.document_id == old_id)
                ).one()
                if existing == len(chunks):
                    return existing

        # Embedding a big file takes minutes. Do it before any write, and end the transaction first, so no database
        # connection sits idle (Neon closes idle ones, which made the later insert fail with "server closed the connection").
        embeddings = embedding_service.embed_documents([c.content for c in chunks])
        session.commit()

        if old is not None:
            session.exec(delete(models.Document).where(models.Document.id == old[0]))  # chunks cascade
            session.flush()

        document = models.Document(filename=filename, content=content, content_hash=content_hash, project_id=project_id)
        session.add(document)
        session.flush()

        for index, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            session.add(
                models.DocumentChunk(
                    document_id=document.id,
                    project_id=project_id,
                    chunk_index=index,
                    content=chunk.content,
                    chunk_metadata=chunk.metadata.model_dump(),
                    embedding=embedding,
                )
            )
            if (index + 1) % INSERT_BATCH == 0:
                session.flush()  # a big book as one INSERT is a huge statement that Neon can drop; send it in batches
        return len(chunks)

    def index_documents(self) -> int:
        """Seed the database from the configured docs directory (upserts each file by name)."""
        total = 0
        with get_session() as session:
            base = Path(settings.docs_directory)
            if not base.exists():
                return 0
            for path in sorted(base.rglob("*")):
                if path.is_file() and path.suffix.lower() in (".md", ".txt"):
                    content = path.read_text(encoding="utf-8")
                    chunks = split_text_into_chunks(content, source_name=path.name)
                    if chunks:
                        total += self._replace_document(session, path.name, content, chunks)
            session.commit()
        return total

    def add_document(
        self, filename: str, content: str, project_id: Optional[UUID] = None, force: bool = False
    ) -> int:
        """Chunk, embed and store one uploaded document in a project, replacing any previous version there.
        Identical content already stored is not embedded again unless `force` (used by reindex)."""
        chunks = split_text_into_chunks(content, source_name=filename)
        if not chunks:
            return 0
        with get_session() as session:
            count = self._replace_document(session, filename, content, chunks, project_id, force)
            session.commit()
        return count

    def get_document_content(self, filename: str, project_id: Optional[UUID] = None) -> Optional[str]:
        """Return the stored original text of a project's document, or None if it does not exist."""
        with get_session() as session:
            return session.exec(
                select(models.Document.content).where(
                    models.Document.filename == filename,
                    self._scope(models.Document.project_id, project_id),
                )
            ).first()

    def list_documents(self, project_id: Optional[UUID] = None) -> List[DocumentInfo]:
        """Return a project's document filenames along with their chunk counts."""
        with get_session() as session:
            rows = session.exec(
                select(models.Document.filename, func.count(models.DocumentChunk.id))
                .join(models.DocumentChunk, models.DocumentChunk.document_id == models.Document.id, isouter=True)
                .where(self._scope(models.Document.project_id, project_id))
                .group_by(models.Document.filename)
                .order_by(models.Document.filename)
            ).all()
        return [DocumentInfo(filename=name, chunks=count) for name, count in rows]

    def delete_document(self, filename: str, project_id: Optional[UUID] = None) -> int:
        """Delete a project's document and its chunks in one statement; returns how many chunks were removed."""
        scope = "project_id IS NULL" if project_id is None else "project_id = :pid"
        params = {"fn": filename}
        if project_id is not None:
            params["pid"] = project_id
        with get_session() as session:
            count = session.execute(
                text(
                    "WITH d AS (DELETE FROM documents WHERE filename = :fn AND " + scope + " RETURNING id) "
                    "SELECT count(*) FROM document_chunks WHERE document_id IN (SELECT id FROM d)"
                ),
                params,
            ).scalar_one()
            session.commit()
        return count

    def _keyword_query(self, query: str) -> str:
        """Free text for plainto_tsquery (AND of the terms); it is always passed as a bound parameter."""
        return query.strip()

    def _keyword_or_query(self, query: str) -> str:
        """Fallback for to_tsquery: the same words joined with OR (word characters only, so it is injection-safe)."""
        return " | ".join(dict.fromkeys(w.lower() for w in WORD_PATTERN.findall(query)))

    def retrieve(self, query: str, top_k: int = 3, project_id: Optional[UUID] = None) -> List[RetrievedPassage]:
        """
        Hybrid retrieval restricted to one project's chunks: dense and keyword searches each
        rank chunks independently, then RRF merges the two lists. Exact-term matches the dense
        search missed can still surface through the keyword side. `project_id=None` searches
        the unscoped (seeded) documents only, never a project's.
        """
        candidate_k = max(top_k * 3, 10)
        query_embedding = embedding_service.embed_query(query)
        ts_query = self._keyword_query(query)

        candidates: Dict[int, dict] = {}
        with get_session() as session:
            # Keep scanning the HNSW index until enough rows pass the project filter (pgvector >= 0.8).
            session.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
            distance = models.DocumentChunk.embedding.cosine_distance(query_embedding)
            dense = session.exec(
                select(models.DocumentChunk.id, models.DocumentChunk.content, models.DocumentChunk.chunk_metadata, distance)
                .where(self._scope(models.DocumentChunk.project_id, project_id))
                .order_by(distance)
                .limit(candidate_k)
            ).all()
            for rank, (cid, content, meta, dist) in enumerate(dense, start=1):
                candidates[cid] = {
                    "content": content,
                    "metadata": meta or {},
                    "distance": float(dist),
                    "vector_rank": rank,
                    "bm25_rank": None,
                }

            if ts_query:
                project_filter = "project_id IS NULL" if project_id is None else "project_id = :pid"
                params = {"k": candidate_k}
                if project_id is not None:
                    params["pid"] = project_id

                def run_keyword(function: str, value: str):
                    return session.execute(
                        text(
                            "SELECT id, content, metadata FROM document_chunks, "
                            f"{function}('english', :q) AS tsq WHERE tsv @@ tsq AND {project_filter} "
                            "ORDER BY ts_rank_cd(tsv, tsq) DESC LIMIT :k"
                        ),
                        {**params, "q": value},
                    ).all()

                keyword = run_keyword("plainto_tsquery", ts_query)
                # A question with one word that no chunk contains matches nothing under AND; retry with OR.
                or_query = self._keyword_or_query(query)
                if not keyword and " | " in or_query:
                    keyword = run_keyword("to_tsquery", or_query)
                for rank, (cid, content, meta) in enumerate(keyword, start=1):
                    item = candidates.setdefault(
                        cid,
                        {
                            "content": content,
                            "metadata": meta or {},
                            "distance": None,
                            "vector_rank": None,
                            "bm25_rank": None,
                        },
                    )
                    item["bm25_rank"] = rank

        if not candidates:
            return []

        for item in candidates.values():
            item["rrf_score"] = sum(
                1.0 / (RRF_K + r) for r in (item["vector_rank"], item["bm25_rank"]) if r
            )

        reranked = sorted(candidates.values(), key=lambda c: c["rrf_score"], reverse=True)[:top_k]

        return [
            RetrievedPassage(
                content=item["content"],
                metadata=ChunkMetadata(
                    source=str(item["metadata"].get("source", "unknown")),
                    section=str(item["metadata"].get("section", "General")),
                ),
                score=item["distance"],
                rrf_score=round(item["rrf_score"], 5),
            )
            for item in reranked
        ]


vector_service = VectorService()
