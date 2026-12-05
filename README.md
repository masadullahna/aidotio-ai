# AIdotIO RAG Assistant (`aidotio-ai`)

Advanced, lean RAG pipeline built with **FastAPI**, **LangChain LCEL**, **Pydantic**, **ONNX Embeddings**, and **ChromaDB**.

## Advanced RAG Pipeline Architecture

```mermaid
flowchart LR
    Docs["Source Documents (.md, .txt)"] --> Chunker["Markdown Section Chunker"]
    Chunker -->|"DocumentChunk"| EmbedDocs["OnnxEmbeddingService (all-MiniLM-L6-v2)"]
    EmbedDocs -->|"Vectors + Metadata"| VectorDB[("ChromaDB")]

    Query(["User Query"]) --> EmbedQuery["OnnxEmbeddingService.embed_query()"]
    EmbedQuery -->|"Dense Search"| VectorDB
    VectorDB -->|"Candidate Chunks"| RRF["Hybrid Scoring & RRF Re-ranking"]
    RRF -->|"Top-K RetrievedPassage"| Prompt["ChatPromptTemplate (Context + Citations)"]
    Prompt --> LLM["ChatOpenRouter (LangChain LCEL)"]
    LLM -->|"Non-Streaming"| Structured["Pydantic Structured Output"]
    LLM -->|"Streaming"| SSE["StrOutputParser (SSE Tokens)"]
```

## Key Features
- **Decoupled Embedding Layer (`embedding_service.py`)**: Abstract `BaseEmbeddingService` + `OnnxEmbeddingService` (`all-MiniLM-L6-v2`) with zero PyTorch bloat.
- **Hybrid Search + RRF Re-ranking (`vector_service.py`)**: Fuses Dense Vector Similarity with Okapi BM25 (`bm25.py`, run over the whole corpus) via Reciprocal Rank Fusion (RRF).
- **LangChain LCEL + Pydantic (`rag_service.py`, `schemas.py`)**: Strict Pydantic validation across chunks, retrieved passages, structured LLM outputs (`RagAnswerSchema`), and SSE events.
- **Document Management**: `POST /documents/upload`, `GET /documents`, `DELETE /documents/{filename}`, `POST /documents/{filename}/reindex`, and `POST /index`.

- **Automated Evaluation (`evaluate.py`, `evals/dataset.json`)**: Measures context relevance (hit rate, MRR, source precision), groundedness (lexical support of the answer by retrieved context) and refusal correctness over answerable and unanswerable questions. Exits non-zero if a metric drops below its threshold.

## Evaluating the RAG Pipeline
```bash
uv run python -m aidotio_ai.evaluate                   # full run, calls the LLM
uv run python -m aidotio_ai.evaluate --retrieval-only  # retrieval metrics only, no LLM
```
Add cases to `evals/dataset.json` (`expected_source` and `expected_section` for answerable questions, `expected_refusal: true` for ones the docs cannot answer). The latest results are written to `evals/last_report.json`.

## Configuration
Set `INTERNAL_API_KEY` in `.env`. Every endpoint except `/` and `/health` requires it in the `X-Internal-Key` header, and the service refuses to start without it. The API gateway sends the same value (`INTERNAL_API_KEY` in its own `.env`), so the AI service should stay bound to `127.0.0.1` and never be exposed directly.

## Running Locally
```bash
uv run fastapi run src/aidotio_ai/main.py --host 127.0.0.1 --port 8000
```
