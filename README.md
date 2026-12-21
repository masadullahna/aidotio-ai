# AIdotIO RAG Assistant (`aidotio-ai`)

The AI service for a document Q&A tool. It reads your documents, finds the right passages, and answers with sources. If the documents do not have the answer, it says so. Built with FastAPI, LangChain and Postgres (pgvector).

API: [`aidotio-api`](https://github.com/masadullahna/aidotio-api). Web app: [`aidotio-web`](https://github.com/masadullahna/aidotio-web) (has the [demo video](https://github.com/masadullahna/aidotio-web#demo)).

```mermaid
flowchart LR
    Docs[Documents] --> Chunk[Split into chunks]
    Chunk --> Embed[Embed with MiniLM]
    Embed --> DB[(pgvector)]
    Q([Question]) --> Search[Search: vectors + keywords]
    DB --> Search
    Search --> LLM[LLM answers with sources]
    LLM --> Out[JSON or stream]
```

## Features
- Search with vectors and keywords, in one project only.
- Answers with sources. Says so when there is no answer.
- Reads md, txt, pdf, docx, pptx, xlsx, csv, json, yaml and html.
- A built-in test of answer quality.

More detail: [`docs/how-it-works.md`](docs/how-it-works.md).

## Quality test
```bash
uv run python -m app.evaluate                   # full run, uses the LLM
uv run python -m app.evaluate --retrieval-only  # search only, no LLM
```
Latest full run: 12 questions on the two sample documents, 0 errors.

| Metric | Score | Needed |
| --- | --- | --- |
| hit rate | 1.0 | 0.8 |
| groundedness | 1.0 | 0.8 |
| refusal accuracy | 1.0 | 0.8 |

All scores: [`evals/report.md`](evals/report.md). Other documents will score differently.

## API docs
Run the service and open `/docs`. Click **Authorize** and enter the `X-Internal-Key` value to try any route.

![Swagger overview](docs/screenshots/swagger-overview.png)

## Run it
```bash
uv sync
cp .env.example .env
uv run alembic upgrade head
uv run fastapi run --host 127.0.0.1 --port 8000
```
Tests: `uv run pytest` (they never touch the real database). Tables: [`DATABASE.md`](DATABASE.md).

| Variable | What it is |
| --- | --- |
| `DATABASE_URL`, `DATABASE_URL_POOLED` | Postgres addresses (direct, and pooled) |
| `INTERNAL_API_KEY` | Shared secret. The service will not start without it |
| `OPENROUTER_API_KEY`, `OPENROUTER_MODEL` | The LLM that writes answers |
| `MAX_UPLOAD_BYTES` | Optional. Largest upload (default 10 MB) |
| `DOCS_DIRECTORY` | Sample documents for `POST /index` |
| `FASTEMBED_CACHE_PATH` | Optional. Where the 90 MB embedding model is saved. The default temp folder is often cleared |

Only the API should call this service. Send the key in the `X-Internal-Key` header (not needed for `/` and `/health`). Do not open the service to the internet.

## License
MIT. See [LICENSE](LICENSE).
