# AIdotIO RAG Assistant (`aidotio-ai`)

The retrieval and answering service of a RAG document assistant, built with **FastAPI**, **LangChain**, **fastembed (ONNX)** and **Neon Postgres (pgvector)**. It indexes documents, finds the right passages with hybrid search, and answers with citations or refuses when the documents do not cover the question. The API gateway is [`aidotio-api`](https://github.com/masadullahna/aidotio-api), the web client is [`aidotio-web`](https://github.com/masadullahna/aidotio-web) (with the [demo video](https://github.com/masadullahna/aidotio-web#demo)).

```mermaid
flowchart LR
    Docs[Documents] --> Chunk[Chunk by section]
    Chunk --> Embed[Embed with MiniLM]
    Embed --> DB[(pgvector)]
    Q([Question]) --> Search[Hybrid search: vectors + BM25, RRF]
    DB --> Search
    Search --> LLM[LLM answer with citations]
    LLM --> Out[JSON or SSE stream]
```

## Features
- Hybrid search (pgvector + Postgres full-text, merged with RRF), limited to one project.
- Answers with citations, and a refusal when the documents do not contain the answer.
- Reads md, txt, pdf (page by page), docx, pptx, xlsx, csv, json, yaml and html.
- A built-in evaluation with a dataset and thresholds.

Details are in [`docs/how-it-works.md`](docs/how-it-works.md).

## Evaluation
```bash
uv run python -m app.evaluate                   # full run, calls the LLM
uv run python -m app.evaluate --retrieval-only  # retrieval only, no LLM
```
Latest full run (12 questions on the two sample NestJS documents, free OpenRouter model, 0 errors):

| Metric | Score | Threshold |
| --- | --- | --- |
| hit rate | 1.0 | 0.8 |
| groundedness | 1.0 | 0.8 |
| refusal accuracy | 1.0 | 0.8 |

More metrics are in [`evals/report.md`](evals/report.md). Scores on other documents will differ.

## API docs (Swagger)
Run the service and open `/docs`. Every route has request and response schemas and error codes; the **Authorize** button takes the `X-Internal-Key` value.

![Swagger overview](docs/screenshots/swagger-overview.png)

## Run it
```bash
uv sync
cp .env.example .env
uv run alembic upgrade head
uv run fastapi run --host 127.0.0.1 --port 8000
```
Tests: `uv run pytest` (they use fake stores and never reach Neon). Tables and indexes are in [`DATABASE.md`](DATABASE.md).

| Variable | Purpose |
| --- | --- |
| `DATABASE_URL`, `DATABASE_URL_POOLED` | Neon Postgres connection strings (direct for migrations, pooled at runtime) |
| `INTERNAL_API_KEY` | Shared secret; the service refuses to start without it |
| `OPENROUTER_API_KEY`, `OPENROUTER_MODEL` | LLM used for answers |
| `MAX_UPLOAD_BYTES` | Optional. Largest upload in bytes (default 10 MB) |
| `DOCS_DIRECTORY` | Sample documents seeded by `POST /index` |
| `FASTEMBED_CACHE_PATH` | Optional. Where the embedding model (about 90 MB) is cached; the default temp folder is wiped by most hosts |

Every endpoint except `/` and `/health` needs `INTERNAL_API_KEY` in the `X-Internal-Key` header, and the API gateway sends it. Never expose this service directly: run it on `127.0.0.1` locally and on a private network when deployed.
