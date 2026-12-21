# How it works

## Details
- **Embeddings** (`embedding_service.py`): `all-MiniLM-L6-v2` through fastembed (ONNX). No PyTorch.
- **Search** (`vector_service.py`): vector search (pgvector HNSW) and keyword search (Postgres full text) are merged with Reciprocal Rank Fusion. Keywords are joined with AND. If nothing matches, they are tried again with OR.
- **Projects**: every document and chunk has a `project_id`. Search only looks inside the asked project. A file name is unique inside a project.
- **Answers** (`rag_service.py`, `schemas.py`): LangChain builds the prompt, and Pydantic checks the output. If the LLM fails while streaming, an `error` event is sent.
- **File types** (`extractors.py`): md, txt, pdf, docx, pptx, xlsx, csv, json, yaml/yml and html, up to 10 MB. Everything is turned into markdown first.
  - PDF: read page by page with `pypdfium2`. Each page is a `## Page N` section, so a source reads `Section: Page 231`.
  - Office files and HTML: `markitdown`.
  - CSV, JSON and YAML: the Python standard library.
  - Scanned PDFs and images do not work (no OCR). Broken, locked or empty files return a clear 400 error.
- **Documents**: `POST /documents` (field `project_id`), `GET /documents?project_id=`, `DELETE /documents/{filename}?project_id=`, `POST /documents/{filename}/reindex?project_id=`, and `POST /index` (adds the sample documents).
  - Uploading the same content again is skipped. The check uses the text, `CHUNKER_VERSION` (in `app/indexer.py`; change it when chunking changes), the chunk size and the model name.
  - Re-index always embeds again.

## Quality test
`app/evaluate.py` checks three things:
- **Search:** hit rate, MRR and source precision.
- **Grounding:** how much of the answer is supported by the retrieved text.
- **Refusal:** whether it refuses when it should.

It exits with an error if a score is below its limit.

To add a question, edit `evals/dataset.json`. For a question the documents can answer, set `expected_source` and `expected_section`. For one they cannot, set `expected_refusal: true`. The full report goes to `evals/last_report.json` (not saved in git). A short summary goes to `evals/report.md`.

## Folders

```
app/
  main.py                 FastAPI app
  routers/                documents.py, rag.py, health.py
  extractors.py           file to markdown
  indexer.py              chunking, hashing, embedding, saving
  vector_service.py       search and ranking
  bm25.py, embedding_service.py
  rag_service.py          prompt, LLM, streaming
  models.py, db.py, schemas.py, dependencies.py, config.py
  evaluate.py             quality test
alembic/                  database migrations
tests/                    tests
evals/dataset.json        test questions
data/sample_docs/         sample documents
```
