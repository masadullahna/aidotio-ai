"""Embedding providers, decoupled from the vector store so models can be swapped."""

from abc import ABC, abstractmethod
from typing import List

from fastembed import TextEmbedding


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


class FastEmbedService(BaseEmbeddingService):
    """
    Local ONNX embeddings via fastembed (all-MiniLM-L6-v2, 384 dimensions).
    Decoupled from VectorService so models can be swapped cleanly.
    """

    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self) -> None:
        """Load the local embedding model."""
        self._model = TextEmbedding(model_name=self.MODEL_NAME)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of chunks, returning an empty list for empty input."""
        if not texts:
            return []
        return [vec.astype(float).tolist() for vec in self._model.embed(texts)]

    def embed_query(self, query: str) -> List[float]:
        """Embed a single search query."""
        return next(iter(self._model.embed([query]))).astype(float).tolist()


embedding_service: BaseEmbeddingService = FastEmbedService()
