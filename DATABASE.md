# Database (`aidotio-ai`)

Neon Postgres with the `pgvector` extension, accessed with SQLModel. Migrations are managed by Alembic (`alembic/versions/`) and only cover the two tables below, never the NestJS tables in the same schema. Runtime uses `DATABASE_URL_POOLED`, migrations use `DATABASE_URL`.

Notation: `n` = rows in the table, `c` = chunks of one document or project, `m` = rows matching a keyword query, `k` = `candidate_k = max(top_k * 3, 10)`.

## Tables

| Table | Column | Type | Notes |
| --- | --- | --- | --- |
| `documents` | `id` | uuid | PK |
| | `project_id` | uuid | nullable, NULL for seeded sample docs. Points at the API's `projects` table, no foreign key (separate services) |
| | `filename` | text | unique within a project |
| | `content` | text | original uploaded text |
| | `content_hash` | text | nullable, sha256 of the text plus chunker version, chunk size and model name; identical re-uploads skip embedding (migration `b8d4e2f1a6c3`) |
| | `created_at` | timestamptz | default `now()` |
| `document_chunks` | `id` | int | PK |
| | `document_id` | uuid | FK to `documents` (ON DELETE CASCADE) |
| | `project_id` | uuid | nullable, copied from the document so retrieval needs no join |
| | `chunk_index` | int | unique together with `document_id` |
| | `content` | text | chunk text |
| | `metadata` | jsonb | `source`, `section` |
| | `embedding` | vector(384) | `all-MiniLM-L6-v2` |
| | `tsv` | tsvector | generated, `to_tsvector('english', content)`, persisted |

## Indexes

| Index | Table | Columns | Type |
| --- | --- | --- | --- |
| `uq_documents_project_filename` | `documents` | `project_id, filename` | unique, partial `WHERE project_id IS NOT NULL` |
| `uq_documents_unscoped_filename` | `documents` | `filename` | unique, partial `WHERE project_id IS NULL` |
| unique constraint | `document_chunks` | `document_id, chunk_index` | btree, also serves the FK and the cascade delete |
| `ix_document_chunks_project_id` | `document_chunks` | `project_id` | btree |
| `document_chunks_embedding_hnsw` | `document_chunks` | `embedding` | HNSW, `vector_cosine_ops` |
| `document_chunks_tsv_gin` | `document_chunks` | `tsv` | GIN |

## Queries and complexity

| Query | Used by | Time | Space | Verdict |
| --- | --- | --- | --- | --- |
| `_find_document` (`filename` + project scope) | upload, reindex, delete | O(log n) | O(1) | **Fixed.** Selects only `id` and `content_hash`; `content` is read only by `get_document_content` |
| `_replace_document` (find, skip if same hash, else delete old with cascade, insert document, embed chunks in one batch, insert chunks) | upload, reindex, seed | O(c) inserts, each HNSW insert is costly; delete is O(c) via the `document_id` index | O(c) | **Fixed.** Same `content_hash` and chunk count: no delete, no embed, no inserts. Reindex passes `force=True` so it still re-chunks. The hash covers the text plus `CHUNKER_VERSION`, the chunk size and the embedding model name, so changing any of them makes the next upload re-embed (bump `CHUNKER_VERSION` in `app/indexer.py` when the chunking logic changes) |
| `list_documents` (`documents LEFT JOIN document_chunks GROUP BY filename`) | `GET /documents` | O(c) per project | O(documents) | OK, does not read `content` |
| `delete_document` (one `WITH d AS (DELETE ... RETURNING id) SELECT count(*) ...`) | `DELETE /documents/{name}` | O(log n + c) | O(1) | **Fixed.** 1 query instead of 3. If a document has 0 chunks it is deleted but still reported as not found (as before) |
| `count` (`SELECT count(*) FROM document_chunks`) | `evaluate.py` only | O(n) full scan | O(1) | OK for its use; avoid on a hot path |
| `retrieve`, dense: `ORDER BY embedding <=> q LIMIT k WHERE project scope` | every question | about O(log n) with HNSW, O(c * 384) if the planner scans the project's rows | O(k) | pgvector applies the project filter after the HNSW scan, so a small project can get too few candidates. **Fixed.** `SET LOCAL hnsw.iterative_scan = relaxed_order` runs first (needs pgvector 0.8+; Neon has 0.8.7), so the scan continues until enough rows pass the project filter |
| `retrieve`, keyword: `tsv @@ plainto_tsquery(...) AND project scope ORDER BY ts_rank_cd DESC LIMIT k` | every question | GIN lookup, then O(m log k) to rank | O(k) | Most expensive part. **Fixed.** Terms are now AND-ed, so `m` is small. If the AND query matches nothing, the same words are retried joined with OR (a second query only in that case). Ranking still has no index support |
| RRF merge (Python) | every question | O(k log k) | O(k) | OK |

## Storage

Text is stored three times: `documents.content`, `document_chunks.content` and the persisted `tsv`. Each chunk also holds a 384-float vector (about 1.5 KB) plus its HNSW entry.

## Before and after

Timings were not measured; the notes below come from the code and the SQL.

| Change | Before | After |
| --- | --- | --- |
| Keyword search | OR of every word, large match set | AND via `plainto_tsquery`, small match set |
| Dense search | project filter applied after the HNSW scan, could return too few rows | `hnsw.iterative_scan = relaxed_order` |
| `_find_document` | loaded the whole `content` | loads `id` and `content_hash` only |
| Same file uploaded again | delete, embed and insert everything | skipped when hash and chunk count match |
| `delete_document` | 3 queries | 1 query |

Verified on the real Neon database with throwaway projects (cleaned up afterwards, 0 leftover rows): identical upload skips embedding, changed content and `force` re-embed, delete returns the right chunk count, projects stay isolated, and keyword and dense retrieval both return results. 118 unit tests pass.

## Remaining improvements

None open.
