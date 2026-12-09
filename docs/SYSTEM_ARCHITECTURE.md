# IntelliRAG – System Architecture

## 1. High-level view

```
┌────────────────────────┐   HTTPS / SSE    ┌──────────────────────────────────────────────┐
│ Streamlit app (Python) │ ───────────────► │ FastAPI backend (Render, Python 3.12)        │
│ streamlit_app/app.py   │ ◄─────────────── │                                              │
│ httpx API client       │                  │  api/routes ─► services ─► rag / ml / dl / ds │
└────────────────────────┘                  │        │            │                         │
        no secrets here                     │        ▼            ▼                         │
                                            │  SQLAlchemy      FAISS index                 │
                                            │  (SQLite / PG)   (chunks.faiss)              │
                                            │        │                                     │
                                            │        ├──► Grok / xAI API   (answers)       │
                                            │        └──► Tavily search    (web research)  │
                                            └──────────────────────────────────────────────┘
```

All API keys (`XAI_API_KEY`, `TAVILY_API_KEY`) live only in the backend environment. The LLM client speaks the OpenAI-compatible chat protocol, so `XAI_BASE_URL`/`XAI_MODEL` can point at xAI Grok or another provider such as Groq.

The vector store uses FAISS and falls back to an exact NumPy index if the FAISS native library cannot load (same exact cosine search).

## 2. Backend layers

| Layer | Package | Responsibility |
|---|---|---|
| API | `app/api/routes/*` | HTTP routing, validation (Pydantic), error mapping |
| Services | `app/services/*` | Extraction (PDF/PPTX/DOCX/spreadsheet/OCR), chunking, embeddings, vector store, retrieval, Grok & Tavily clients |
| RAG | `app/rag/*` | Reranking, prompt building, citations, end-to-end pipeline |
| Machine learning | `app/machine_learning/*` | TF-IDF classifiers, K-Means, similarity, evaluation |
| Deep learning | `app/deep_learning/*` | Transformer introspection, embedding demos, semantic search |
| Data science | `app/data_science/*` | NLTK/spaCy preprocessing, NumPy lab, Pandas DataFrames, statistics, Matplotlib/Seaborn |
| Persistence | `app/database/*` | SQLAlchemy models + session |
| Core | `app/core/*` | Settings (`.env`), API-key guard, rate limiter, filename sanitising |

## 3. Data model

* `documents` – file info, status/progress, extracted text, headings, tables, metadata, predicted/user label.
* `chunks` – text, page/slide, heading, **embedding (float32 bytes)**, cluster id. `chunks.id` is the FAISS vector id.
* `conversations`, `messages` – chat history; `messages.sources` stores the citations shown to the user.
* `classification_results`, `training_examples`, `model_runs` – ML activity, user-supplied labels, measured metrics.

Embeddings are stored in the DB *and* in FAISS. FAISS is the fast index; the DB copy lets the index be rebuilt
automatically at start-up (`sync_index_with_db`) if the index file is missing or out of sync.

## 4. Document processing pipeline (background task)

1. `POST /api/documents/upload` validates extension + size, sanitises the filename, stores the file, creates a `Document` row (`queued`) and schedules `process_document`.
2. Extractor chosen by extension → `ExtractedDocument` (pages/slides, headings, tables, metadata). PDF pages with no text layer are OCR'd with Tesseract when available.
3. Text cleaned, split into sentence-aware chunks (size/overlap configurable) that never cross page boundaries.
4. Chunks embedded in batches by Sentence-Transformers; vectors normalised.
5. Vectors added to FAISS; document marked `processed` (`progress` 5→35→55→85→100 is exposed to the UI).
6. Any exception → status `failed` with the error message.

Deleting a document removes its FAISS vectors, DB chunks, classification rows and the stored file.

## 5. Request flow – chat

`POST /api/chat/stream` → `pipeline.prepare` (retrieve, optional Tavily search, build prompt) → first SSE event `meta` (sources) → `token` events streamed from Grok → message persisted → `done`.

## 6. Security and performance

File-type allow-list, size cap, sanitised names, CORS allow-list, optional `X-API-Key`, per-IP sliding-window rate limiter, structured logging, global exception handler (no stack traces to clients), background processing, batch embedding, indexed foreign keys.

## 7. Deployment topology

The Streamlit app runs separately (e.g. Streamlit Community Cloud) and calls the API; Render runs the FastAPI service with a persistent disk (`/var/data`) for uploads, FAISS index and models, and a managed PostgreSQL. See `DEPLOYMENT.md`.
