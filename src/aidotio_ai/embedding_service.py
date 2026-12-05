"""Embedding providers, decoupled from the vector store so models can be swapped."""

from abc import ABC, abstractmethod
from typing import List
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction


class BaseEmbeddingService(ABC):
    """Abstract contract for embedding providers in the RAG pipeline."""

    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate vector embeddings for a batch of document chunks."""
        pass

    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        """Generate a vector embedding for a single search query."""
        pass


class OnnxEmbeddingService(BaseEmbeddingService):
    """
    Lightweight local ONNX embedding layer (all-MiniLM-L6-v2).
    Decoupled from VectorService so models can be swapped cleanly.
    """

    def __init__(self) -> None:
        """Load the default local ONNX embedding function."""
        self._ef = DefaultEmbeddingFunction()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of chunks, returning an empty list for empty input."""
        if not texts:
            return []
        raw_embeddings = self._ef(texts)
        return [list(map(float, vec)) for vec in raw_embeddings]

    def embed_query(self, query: str) -> List[float]:
        """Embed a single search query."""
        raw_embeddings = self._ef([query])
        return list(map(float, raw_embeddings[0]))


embedding_service: BaseEmbeddingService = OnnxEmbeddingService()
