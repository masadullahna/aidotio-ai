"""ChromaDB-backed hybrid retriever (dense vectors + BM25 fused with RRF)."""

import time
import chromadb
from pathlib import Path
from typing import List, Dict, Optional
from aidotio_ai.bm25 import BM25Index
from aidotio_ai.config import settings
from aidotio_ai.indexer import load_documents_from_dir
from aidotio_ai.embedding_service import embedding_service
from aidotio_ai.schemas import (
    ChunkMetadata,
    DocumentChunk,
    DocumentInfo,
    RetrievedPassage,
)


class VectorService:
    """
    Hybrid Vector Store & Retriever using decoupled EmbeddingService
    and Reciprocal Rank Fusion (RRF) fusing Dense + BM25 rankings.
    """

    def __init__(self) -> None:
        """Initialize persistent ChromaDB client and collection."""
        Path(settings.chroma_persist_directory).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=settings.chroma_persist_directory)
        self.collection = self.client.get_or_create_collection(name="tech_docs")
        self._bm25: Optional[BM25Index] = None
        self._bm25_corpus: List[dict] = []

    def _invalidate_bm25(self) -> None:
        """Drop the cached BM25 index; it is rebuilt lazily on the next retrieval."""
        self._bm25 = None

    def _get_bm25(self) -> Optional[BM25Index]:
        """Build (or reuse) the BM25 index over every chunk currently in ChromaDB."""
        if self._bm25 is None:
            data = self.collection.get(include=["documents", "metadatas"])
            docs = data.get("documents") or []
            metas = data.get("metadatas") or []
            self._bm25_corpus = [
                {"content": d, "metadata": m or {}} for d, m in zip(docs, metas)
            ]
            self._bm25 = BM25Index(docs) if docs else None
        return self._bm25

    def index_documents(self) -> int:
        """Rebuild the vector collection from all documents in the configured docs directory."""
        chunks = load_documents_from_dir(settings.docs_directory)

        if not chunks:
            return 0

        self.client.delete_collection("tech_docs")
        self.collection = self.client.get_or_create_collection(name="tech_docs")
        self._invalidate_bm25()

        documents = [c.content for c in chunks]
        metadatas = [c.metadata.model_dump() for c in chunks]
        embeddings = embedding_service.embed_documents(documents)
        ids = [f"doc_{i}" for i in range(len(chunks))]

        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
            ids=ids,
        )
        return len(chunks)

    def add_document_chunks(self, filename: str, chunks: List[DocumentChunk]) -> int:
        """Upsert chunks for a single uploaded document into ChromaDB."""
        if not chunks:
            return 0

        try:
            self.collection.delete(where={"source": filename})
        except Exception:
            pass
        self._invalidate_bm25()

        documents = [c.content for c in chunks]
        metadatas = [c.metadata.model_dump() for c in chunks]
        embeddings = embedding_service.embed_documents(documents)
        ts = int(time.time() * 1000)
        ids = [f"{filename}_{ts}_{i}" for i in range(len(chunks))]

        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
            ids=ids,
        )
        return len(chunks)

    def list_documents(self) -> List[DocumentInfo]:
        """Return all indexed document filenames along with their chunk counts."""
        data = self.collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []
        counts: Dict[str, int] = {}
        for meta in metadatas:
            if meta and "source" in meta:
                src = str(meta["source"])
                counts[src] = counts.get(src, 0) + 1
        return [
            DocumentInfo(filename=name, chunks=count)
            for name, count in sorted(counts.items())
        ]

    def delete_document(self, filename: str) -> int:
        """Delete all vector chunks belonging to the given filename."""
        existing = self.collection.get(where={"source": filename})
        count = len(existing.get("ids") or [])
        if count > 0:
            self.collection.delete(where={"source": filename})
            self._invalidate_bm25()
        return count

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievedPassage]:
        """
        Hybrid retrieval: dense vector search and BM25 keyword search each rank
        chunks independently, then Reciprocal Rank Fusion merges the two lists.
        BM25 runs over the whole corpus, so exact-term matches the dense search
        missed can still surface.
        """
        candidate_k = max(top_k * 3, 10)
        query_embedding = embedding_service.embed_query(query)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=candidate_k,
            include=["documents", "metadatas", "distances"],
        )

        if not results or not results.get("documents") or not results["documents"][0]:
            return []

        docs = results["documents"][0]
        metas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(docs)
        dists = results["distances"][0] if results.get("distances") else [None] * len(docs)

        # Keyed by chunk content: the same chunk found by both searches must fuse into one entry.
        candidates: Dict[str, dict] = {}
        for idx, (doc, meta, dist) in enumerate(zip(docs, metas, dists)):
            candidates[doc] = {
                "content": doc,
                "metadata": meta or {},
                "distance": dist,
                "vector_rank": idx + 1,
                "bm25_rank": None,
            }

        bm25 = self._get_bm25()
        if bm25 is not None:
            scores = bm25.score(query)
            ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            ranked = [i for i in ranked[:candidate_k] if scores[i] > 0]
            for rank, i in enumerate(ranked, start=1):
                entry = self._bm25_corpus[i]
                item = candidates.setdefault(
                    entry["content"],
                    {
                        "content": entry["content"],
                        "metadata": entry["metadata"],
                        "distance": None,
                        "vector_rank": None,
                        "bm25_rank": None,
                    },
                )
                item["bm25_rank"] = rank

        rrf_k = 60
        for item in candidates.values():
            item["rrf_score"] = sum(
                1.0 / (rrf_k + r) for r in (item["vector_rank"], item["bm25_rank"]) if r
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
