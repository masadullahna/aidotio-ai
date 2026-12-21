# AIdotIO RAG Assistant (`aidotio-ai`)

Advanced, lean RAG pipeline built with **FastAPI**, **LangChain LCEL**, **Pydantic**, **fastembed (ONNX) embeddings**, **SQLModel + Alembic**, and **Neon Postgres (pgvector)**.

## Advanced RAG Pipeline Architecture

```mermaid
flowchart LR
    Docs[Source documents] --> Chunker[Markdown section chunker]
    Chunker --> EmbedDocs[ONNX embedding MiniLM]
    EmbedDocs --> VectorDB[(Neon Postgres + pgvector)]

    Query([User query]) --> EmbedQuery[Embed query]
    EmbedQuery --> VectorDB
    VectorDB --> RRF[Hybrid search BM25 and RRF]
    RRF --> Prompt[Prompt with context and citations]
    Prompt --> LLM[ChatOpenRouter LCEL]
    LLM --> Structured[Pydantic structured output]
    LLM --> SSE[Streaming SSE tokens]
```

Demo video of the whole app: [aidotio-web](https://github.com/masadullahna/aidotio-web#demo-video).

## Key Features
- **Decoupled Embedding Layer (`embedding_service.py`)**: Abstract `BaseEmbeddingService` + `FastEmbedService` (`all-MiniLM-L6-v2`, ONNX) with zero PyTorch bloat.
- **Hybrid Search + RRF Re-ranking (`vector_service.py`)**: Fuses dense vector similarity (pgvector HNSW, `hnsw.iterative_scan = relaxed_order` so the project filter still returns enough rows) with Postgres full-text search (tsvector + GIN) via Reciprocal Rank Fusion (RRF). Keywords are AND-ed (`plainto_tsquery`); if that matches nothing the same words are retried with OR.
- **Projects**: every document and chunk belongs to a project (`project_id`), and retrieval only searches the requested project. Filenames are unique per project.
- **LangChain LCEL + Pydantic (`rag_service.py`, `schemas.py`)**: Strict Pydantic validation across chunks, retrieved passages, structured LLM outputs (`RagAnswerSchema`), and SSE events.
- **Multi-format ingestion (`extractors.py`)**: Uploads of `.md`, `.txt`, `.pdf`, `.docx`, `.pptx`, `.xlsx`, `.csv`, `.json`, `.yaml`/`.yml` and `.html` (up to 10 MB) are converted to markdown before chunking: PDFs are read page by page with `pypdfium2` (each page becomes a `## Page N` section, so citations read `Section: Page 231`), Office files and HTML with `markitdown`, and CSV, JSON and YAML with the standard library; the extracted text is what gets stored. Scanned PDFs and images are not supported (no OCR); corrupt, password-protected or text-less files return a clear 400.
- **Document Management**: `POST /documents` (form field `project_id`), `GET /documents?project_id=`, `DELETE /documents/{filename}?project_id=`, `POST /documents/{filename}/reindex?project_id=`, and `POST /index` (seeds the sample docs). Uploading the same content again is skipped: `documents.content_hash` covers the text, `CHUNKER_VERSION` (in `app/indexer.py`, bump it when chunking changes), the chunk size and the model name. Reindex always re-embeds.

- **Automated Evaluation (`evaluate.py`, `evals/dataset.json`)**: Measures context relevance (hit rate, MRR, source precision), groundedness (lexical support of the answer by retrieved context) and refusal correctness over answerable and unanswerable questions. Exits non-zero if a metric drops below its threshold.

## Evaluating the RAG Pipeline
```bash
uv run python -m app.evaluate                   # full run, calls the LLM
uv run python -m app.evaluate --retrieval-only  # retrieval metrics only, no LLM
```
Add cases to `evals/dataset.json` (`expected_source` and `expected_section` for answerable questions, `expected_refusal: true` for ones the docs cannot answer). The latest results are written to `evals/last_report.json`. A short summary (date, model, scores) is written to [`evals/report.md`](evals/report.md).

Latest full run (12 cases on the sample NestJS documents, `top_k = 3`, free OpenRouter model, 0 errors):

| Metric | Score | Threshold |
| --- | --- | --- |
| hit rate | 1.0 | 0.8 |
| MRR | 1.0 | |
| source precision | 0.625 | |
| groundedness | 1.0 | 0.8 |
| answer keyword rate | 1.0 | |
| refusal accuracy | 1.0 | 0.8 |

The dataset only covers the two sample NestJS documents; scores on other documents will differ.

## API docs (Swagger)
Open `/docs` on a running service. Every route has a summary, request and response schemas and its error codes; the **Authorize** button takes the `X-Internal-Key` value. The raw spec is at `/openapi.json`.

![Swagger overview](docs/screenshots/swagger-overview.png)

![Ask a question](docs/screenshots/swagger-query.png)

## Configuration
Copy `.env.example` to `.env` and set:

| Variable | Purpose |
| --- | --- |
| `DATABASE_URL` | Neon Postgres connection string (direct, used by Alembic migrations) |
| `DATABASE_URL_POOLED` | Pooled connection string, preferred at runtime |
| `INTERNAL_API_KEY` | Shared secret; the service refuses to start without it |
| `OPENROUTER_API_KEY`, `OPENROUTER_MODEL` | LLM used for answers |
| `MAX_UPLOAD_BYTES` | Optional. Largest accepted upload in bytes (default `10000000`, 10 MB) |
| `DOCS_DIRECTORY` | Sample documents seeded by `POST /index` |
| `FASTEMBED_CACHE_PATH` | Optional real environment variable: where the embedding model (about 90 MB) is cached. The default is the temp folder, which most hosts wipe |

Every endpoint except `/` and `/health` requires `INTERNAL_API_KEY` in the `X-Internal-Key` header. The API gateway sends the same value (`INTERNAL_API_KEY` in its own `.env`), so the service must never be exposed directly: run it on `127.0.0.1` locally and on a private network when deployed.

## Database
Tables are created by Alembic, not at startup:
```bash
uv run alembic upgrade head
```
Tables, indexes and query notes are in [`DATABASE.md`](DATABASE.md).

## Running Locally
```bash
uv run fastapi run --host 127.0.0.1 --port 8000
```

## Tests
```bash
uv run pytest
```
They use fake stores and a dummy database URL, so they never reach Neon.

## Project Layout
```
aidotio-ai/
├── app/
│   ├── main.py                 FastAPI app
│   ├── routers/                documents.py, rag.py, health.py
│   ├── extractors.py           file -> markdown (PDF page by page, Office files, text)
│   ├── indexer.py              chunking, hashing, embedding, storing
│   ├── vector_service.py       pgvector + BM25 retrieval, RRF ranking
│   ├── bm25.py, embedding_service.py
│   ├── rag_service.py          prompt, LLM chain, streaming
│   ├── models.py, db.py, schemas.py, dependencies.py, config.py
│   └── evaluate.py             RAG evaluation runner
├── alembic/                    database migrations
├── tests/                      pytest suite
├── evals/dataset.json          evaluation questions
├── data/sample_docs/           sample documents
├── DATABASE.md                 tables and indexes
├── .env.example
└── pyproject.toml, uv.lock
```
