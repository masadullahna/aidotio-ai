# How it works

## Features in detail
- **Embeddings (`embedding_service.py`)**: an abstract `BaseEmbeddingService` and `FastEmbedService` (`all-MiniLM-L6-v2`, ONNX), with no PyTorch.
- **Hybrid search (`vector_service.py`)**: dense vector similarity (pgvector HNSW, `hnsw.iterative_scan = relaxed_order` so the project filter still returns enough rows) is fused with Postgres full-text search (tsvector + GIN) by Reciprocal Rank Fusion (RRF). Keywords are AND-ed (`plainto_tsquery`); if that matches nothing, the same words are retried with OR.
- **Projects**: every document and chunk belongs to a project (`project_id`), and retrieval only searches the requested project. Filenames are unique per project.
- **LangChain LCEL + Pydantic (`rag_service.py`, `schemas.py`)**: strict validation of chunks, retrieved passages, structured LLM output (`RagAnswerSchema`) and SSE events. If the LLM fails mid-stream, an `error` event is sent.
- **Multi-format ingestion (`extractors.py`)**: `.md`, `.txt`, `.pdf`, `.docx`, `.pptx`, `.xlsx`, `.csv`, `.json`, `.yaml`/`.yml` and `.html` (up to 10 MB) are converted to markdown before chunking. PDFs are read page by page with `pypdfium2` (each page becomes a `## Page N` section, so citations read `Section: Page 231`), Office files and HTML with `markitdown`, and CSV, JSON and YAML with the standard library. Scanned PDFs and images are not supported (no OCR); corrupt, password-protected or text-less files return a clear 400.
- **Documents**: `POST /documents` (form field `project_id`), `GET /documents?project_id=`, `DELETE /documents/{filename}?project_id=`, `POST /documents/{filename}/reindex?project_id=`, and `POST /index` (seeds the sample docs). Uploading the same content again is skipped: `documents.content_hash` covers the text, `CHUNKER_VERSION` (in `app/indexer.py`, bump it when chunking changes), the chunk size and the model name. Reindex always re-embeds.

## Evaluation
`app/evaluate.py` measures context relevance (hit rate, MRR, source precision), groundedness (lexical support of the answer by the retrieved context) and refusal correctness over answerable and unanswerable questions. It exits non-zero if a metric drops below its threshold.

Add cases to `evals/dataset.json`: `expected_source` and `expected_section` for answerable questions, `expected_refusal: true` for ones the documents cannot answer. The full report goes to `evals/last_report.json` (not committed) and a short summary to `evals/report.md`.

## Project layout

```
app/
  main.py                 FastAPI app
  routers/                documents.py, rag.py, health.py
  extractors.py           file -> markdown (PDF page by page, Office files, text)
  indexer.py              chunking, hashing, embedding, storing
  vector_service.py       pgvector + BM25 retrieval, RRF ranking
  bm25.py, embedding_service.py
  rag_service.py          prompt, LLM chain, streaming
  models.py, db.py, schemas.py, dependencies.py, config.py
  evaluate.py             RAG evaluation runner
alembic/                  database migrations
tests/                    pytest suite (fake stores, dummy database URL)
evals/dataset.json        evaluation questions
data/sample_docs/         sample documents
```
