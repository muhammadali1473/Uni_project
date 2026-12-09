# IntelliRAG – AI-Powered Research & Document Intelligence

Upload many documents and ask questions with cited answers (RAG + an LLM). The app has four screens: **Dashboard, Chat,
My Documents (upload) and History**. The ML, deep-learning and data-science modules (classifier, K-Means, similarity,
embeddings, NumPy/Pandas, charts) live in the backend and are exposed through the REST API (`/docs`) and covered by tests.
Python/FastAPI back end, React front end (served together on one port).

```
Uni-project/
├── run.py / run.bat    one-command launcher
├── backend/            FastAPI app (routes, services, rag, machine_learning, deep_learning, data_science, database)
├── frontend/           React + Vite + Tailwind UI
├── student_engine/     original Student Early-Warning project (Streamlit)
├── docs/               report, architecture, ML/DL explanation, RAG workflow, viva prep, deployment
└── render.yaml         Render blueprint (backend + Postgres + disk)
```

## Run (from this folder, nothing else needed)
```powershell
python run.py            # app + API on http://localhost:8000
python run.py --dev      # React hot-reload on http://localhost:5173
python run.py --classic  # student_engine app
python run.py --test     # all tests
```
First run sets up the venv, installs packages, builds React and creates `backend/.env` (add `XAI_API_KEY`).

## Features
Multi-file upload (PDF, PPT/PPTX, DOC/DOCX, TXT, CSV, XLSX, MD, images) · OCR · sentence-aware chunking ·
MiniLM embeddings (PyTorch) · FAISS · reranking · streamed cited answers · document / web / combined modes ·
summaries, comparisons, MCQs, flashcards · TF-IDF + LogReg/NaiveBayes classifier on **your** labels ·
K-Means topic clusters · similarity · evaluation (accuracy/P/R/F1/confusion matrix) · NumPy lab · Pandas dataset
explorer + exports · Matplotlib/Seaborn charts · transformer introspection.

## Honesty notes
* The transformer is **pretrained and used for inference only**.
* The classifier trains **only on labels you provide**; with too little data it refuses and reports no metrics.
* Web research is only claimed when Tavily is configured **and** a search actually ran.

## Docs
`docs/PROJECT_REPORT.md` · `SYSTEM_ARCHITECTURE.md` · `ML_DL_EXPLANATION.md` · `RAG_WORKFLOW.md` · `VIVA_PREPARATION.md` · `DEPLOYMENT.md`

## Tests
`python run.py --test`

**Last recorded run (2026-12-06, Windows, Python 3.12):** 54 passed, 2 skipped, 0 failed in 89 s.
Skipped: the OCR test (Tesseract not installed on that machine) and the live Grok test (runs only if `LIVE_XAI_API_KEY` is set).
The Grok client tests use a mocked HTTP transport, so they verify request/stream handling, not xAI itself.
On that machine FAISS's native library was blocked by an OS policy, so the exact NumPy fallback index was used
(same exact cosine search); `/api/health` reports which backend is active.
