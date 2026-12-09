# IntelliRAG – AI-Powered Research & Document Intelligence System
### University Project Report – Machine Learning & Deep Learning

---

## 1. Introduction
IntelliRAG is a full-stack application that turns a student's uploaded documents (PDF, PPTX, DOCX, spreadsheets, text, scanned images) into a searchable, question-answering knowledge base. It combines Retrieval-Augmented Generation (RAG), classical Machine Learning (scikit-learn), Deep Learning (PyTorch transformer embeddings), NLP and data-science modules, with a Streamlit front end and a Python FastAPI back end.

## 2. Problem Statement
Course material is scattered over many files in many formats. Keyword search ignores meaning; general chatbots do not know the student's material and may fabricate answers and references. Students need answers that are (a) drawn from their own documents, (b) cited, and (c) transparent about what is and is not known.

## 3. Objectives
1. Ingest multiple documents in many formats, with OCR for scans.
2. Build a RAG pipeline with transformer embeddings and a vector database.
3. Generate cited answers with Grok (xAI), with optional web research (Tavily).
4. Implement real ML (TF-IDF + Logistic Regression / Naive Bayes, K-Means, similarity) with honest evaluation.
5. Demonstrate Deep Learning (transformer embeddings, semantic search) and explain it correctly.
6. Use NumPy, Pandas, Matplotlib and Seaborn meaningfully.
7. Provide a professional UI and a deployable architecture (Streamlit + Render).

## 4. Existing System
Keyword search (Ctrl+F, file explorer), generic chatbots (no access to private documents, no citations), and "chat with PDF" tools that typically offer a single document, hide their methods and offer no analytics or ML transparency.

## 5. Proposed System
IntelliRAG indexes many documents at once, retrieves by meaning, answers with numbered citations, offers document intelligence (summaries, comparisons, MCQs, flashcards), and provides ML, deep-learning and data-science modules (classification, clustering, similarity, embeddings, statistics, charts) in the back end, reachable through the REST API and verified by tests — all computed from real data. The web UI was deliberately kept simple: Dashboard, Chat, Documents and History.

## 6. System Architecture
See `SYSTEM_ARCHITECTURE.md`. Streamlit app → FastAPI (Render) → SQLAlchemy DB + FAISS index; external calls to Grok and Tavily only from the back end.

## 7. Python Libraries
FastAPI, Uvicorn, Pydantic, SQLAlchemy, NumPy, Pandas, Matplotlib, Seaborn, scikit-learn, PyTorch, Sentence-Transformers, FAISS, NLTK, spaCy, PyMuPDF, python-pptx, python-docx, openpyxl, Pillow, pytesseract, httpx, joblib, pytest. Each has a concrete role (table in `ML_DL_EXPLANATION.md`). LangChain was evaluated and deliberately not used: the pipeline is small enough to implement directly, which is easier to explain and test.

## 8. NumPy Implementation (`data_science/numpy_operations.py`, `machine_learning/similarity.py`)
Vector algebra (dot, norm, Euclidean distance, cosine and angle), matrix algebra (product, transpose, determinant, inverse, eigenvalues, SVD), manual cosine-similarity matrices, statistics of the real embedding matrix, and PCA computed via SVD of the centred matrix. Results are verified against NumPy/scikit-learn ground truth in the tests.

## 9. Pandas Implementation (`data_science/dataframe_manager.py`)
Builds DataFrames from the database (documents, chunks), engineers features (`words_per_page`, `size_kb`), cleans (duplicates, missing values, label filling) with a cleaning log, summarises (`describe`, dtypes, missing), filters/searches, serves paginated JSON and exports CSV/XLSX. Spreadsheet uploads are read with `read_csv/read_excel`.

## 10. Matplotlib Implementation (`data_science/visualization.py`)
Server-side figures (Agg backend) for document distributions, histograms, K-Means PCA cluster plot, per-class metric bars and line plots, returned as base64 PNG to the UI.

## 11. Seaborn Implementation
Confusion-matrix heatmaps, correlation heatmap of document features, TF-IDF/semantic similarity heatmaps, and styled bar/histogram/scatter plots.

## 12. Machine Learning Algorithms
TF-IDF + Logistic Regression and Multinomial Naive Bayes for classification into nine categories; K-Means (k chosen by silhouette) over chunk embeddings; TF-IDF and semantic cosine similarity; evaluation with accuracy, precision, recall, F1, classification report and confusion matrix. Training data comes only from user labels; the app refuses to train or report metrics when data is insufficient. An optional 20 Newsgroups benchmark demonstrates evaluation on a standard dataset. Details: `ML_DL_EXPLANATION.md`.

## 13. Deep Learning Models
`sentence-transformers/all-MiniLM-L6-v2` (6-layer transformer, 384-d) executed with PyTorch. **It is a pretrained model used for inference only; it was not trained or fine-tuned in this project.**

## 14. Natural Language Processing
Cleaning (hyphen repair, whitespace), sentence splitting, regex tokenisation, stop-word removal, WordNet lemmatisation, keyword extraction (NLTK), named-entity recognition (spaCy), TF-IDF vectorisation, transformer tokenisation (WordPiece).

## 15. Transformer Architecture
Token + positional embeddings → 6 × (multi-head self-attention + feed-forward, residual + layer-norm) → mean pooling → L2 normalisation. The `/api/dl/models` endpoint reads these facts from the loaded model object rather than hard-coding them.

## 16. RAG Workflow
See `RAG_WORKFLOW.md`: extract → clean → chunk → embed → FAISS → query embedding → top-K → threshold → rerank → prompt → Grok → cited answer.

## 17. Grok API Integration (`services/grok_service.py`)
HTTPS `POST {XAI_BASE_URL}/chat/completions` with `Authorization: Bearer <XAI_API_KEY>`, model from `XAI_MODEL`, `stream: true` for Server-Sent Events (`data: {...}` chunks, terminated by `[DONE]`). Errors (401, rate limit, network) are translated into clear messages. The key is read from the server environment only. Grok writes answers, summaries, comparisons and study material; it does not replace the ML/DL components. The client is OpenAI-compatible, so any such provider works; during development it ran against Groq (`openai/gpt-oss-120b`) by changing `XAI_BASE_URL` and `XAI_MODEL`.

## 18. Vector Database
FAISS `IndexIDMap2(IndexFlatIP)` on L2-normalised vectors (exact cosine search). Vector ids equal chunk primary keys so deletion is exact. The index is persisted and auto-rebuilt from embeddings stored in the DB. pgvector/Chroma are viable alternatives at larger scale.

## 19. Database Design
Tables: `documents`, `chunks` (with embedding bytes and cluster id), `conversations`, `messages` (with stored citations), `classification_results`, `training_examples`, `model_runs`. SQLite locally; PostgreSQL in production via `DATABASE_URL`.

## 20. Implementation
Back end under `backend/app` (routes, services, rag, machine_learning, deep_learning, data_science, database, core); front end under `streamlit_app`. Background processing with FastAPI `BackgroundTasks`; progress is stored on the document row and polled by the UI.

## 21. Testing
`backend/tests` contains tests for PDF/PPTX/DOCX/CSV/XLSX/text extraction, OCR (runs only if Tesseract is installed), preprocessing, chunking, NumPy and Pandas logic, embeddings and FAISS retrieval, reranking, prompt construction, the Grok client (with a mocked transport; a live test runs only if `LIVE_XAI_API_KEY` is set), classification, K-Means, evaluation, visualisation and the REST API. Run: `cd backend && venv\Scripts\python -m pytest -v`.
**Results:** see "Test results" at the end of `README.md` (recorded from an actual run).

## 22. Limitations
* Single-user; no authentication (optional shared API key only).
* Classifier accuracy depends on how many labelled examples the user supplies.
* Tesseract, spaCy model and LibreOffice (legacy `.doc/.ppt`) must be installed separately.
* Grok (or another LLM provider) and Tavily require API keys and internet access.
* The ML/DL/data-science modules have no screens in the simplified UI; they are used through the API.
* Exact FAISS search and in-process background tasks suit small/medium corpora, not millions of chunks.
* No evaluation of answer faithfulness (e.g. RAGAS) yet.

## 23. Future Improvements
User accounts and per-user indexes; hybrid BM25 + dense retrieval; cross-encoder reranking; fine-tuning the embedding model on course data; pgvector; Celery job queue; object storage (S3); answer-quality evaluation; multilingual models.
