# RAG Workflow

Retrieval-Augmented Generation lets a language model answer from *your* documents instead of from memory,
which reduces hallucination and allows citations.

## Indexing (once per document)

| # | Step | Code |
|---|---|---|
| 1 | Upload | `api/routes/documents.py` |
| 2 | Extract text, headings, tables, pages | `services/*_processor.py` |
| 3 | Clean text | `data_science/preprocessing.clean_text` |
| 4 | Chunk (sentence-aware, overlap) | `services/chunking_service.py` |
| 5 | Metadata (page/slide, heading, doc id) | `database/models.Chunk` |
| 6 | Embed (MiniLM, 384-d, normalised) | `services/embedding_service.py` |
| 7 | Store vectors | `services/vector_store.py` (FAISS) |

## Querying (every question)

| # | Step | Detail |
|---|---|---|
| 8 | Embed the question | same model, same normalisation |
| 9 | Retrieve | FAISS exact inner-product search = cosine similarity; over-fetches `3×top_k` |
| 10 | Filter | similarity threshold, optional `document_ids` / `category` filters |
| 11 | Rerank | `0.8·semantic + 0.2·lexical-overlap`; per-document cap so multi-document questions are balanced |
| 12 | Build prompt | numbered `SOURCES`, mode rules, style preset, custom instructions, last 8 messages |
| 13 | Generate | Grok via xAI Chat Completions (streamed over SSE) |
| 14 | Cite | `[n]` markers map to stored source objects (file, page, similarity, snippet) |

## Multi-document example

"Explain supervised learning and compare it with unsupervised learning using my uploaded lectures."
The question embedding is compared against *all* chunks. Chunks about supervised learning from lecture 2 and
unsupervised learning from lecture 5 both rank highly; the per-document cap prevents one lecture from filling
all slots, so the prompt contains passages from several files and Grok writes one combined, cited answer.

## Not-found behaviour

If retrieval finds nothing above the threshold, the system prompt tells Grok to state plainly that the documents
do not cover the question, and the UI shows a note. In web/combined mode, if Tavily is not configured or fails,
the response includes a note that **no live search was performed** — the app never claims otherwise.

## Tunable parameters

`CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `SIMILARITY_THRESHOLD` (env) and per-request `top_k`, `threshold`,
`document_ids`, `category`.
