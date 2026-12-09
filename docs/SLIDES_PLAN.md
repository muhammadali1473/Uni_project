# IntelliRAG – 5-slide presentation plan

Project: **IntelliRAG – AI-Powered Research & Document Intelligence** (plus the original *Student Early-Warning Engine*).
Runs locally: `python run.py` → http://localhost:8000

---

## Slide 1 – What we built
**Title:** IntelliRAG – Ask your documents, get cited answers
- Type of project: **AI web application** (full-stack) using **RAG – Retrieval-Augmented Generation**.
- Problem: reading many PDFs/Word/Excel files to find one answer is slow; plain chatbots invent answers.
- Solution: upload documents → ask in plain language → answer **with sources** (file + page). If the answer is not in the documents it says so.
- Extra: web research mode, summaries, comparisons, MCQs/flashcards, and an ML/data-science lab.
- Bonus project: Student Early-Warning Engine (predicts Poor / Average / Good performance, KNN written from scratch).
- Screens: Dashboard · Chat · Documents · History.

## Slide 2 – How it works (pipeline diagram)
Upload → extract text (PDF, DOCX, PPTX, XLSX, CSV, TXT, images via OCR) → split into chunks (800 characters, 120 overlap) → **embeddings** (MiniLM, 384 numbers per chunk) → vector index → question → find the top 6 matching chunks → **rerank** (80% meaning + 20% keyword match) → send chunks + question to the **LLM** → cited answer streamed to the screen.
- Modes: **Documents** · **Web** · **Both**.
- Multi-question messages are split so each question is searched separately.
- Tech: Python **FastAPI** backend · **React + Vite + Tailwind** front end · SQLite database (PostgreSQL ready).

## Slide 3 – Machine learning, deep learning, data science
| Area | What we use |
|---|---|
| Deep learning | **Sentence-Transformers `all-MiniLM-L6-v2`** (PyTorch) – pretrained, inference only, we do not train it |
| Search | Cosine similarity over normalised vectors (exact NumPy index; FAISS if available) |
| Machine learning | **TF-IDF + Logistic Regression / Naive Bayes** classifier (trains only on labels the user gives), **K-Means** topic clusters, similarity matrices, accuracy / precision / recall / F1 / confusion matrix |
| Data science | **NumPy, Pandas**, Matplotlib / Seaborn charts, NLTK + spaCy text cleaning |
| Original project | KNN written in pure NumPy, rule-based system, ensemble, trend forecasting |
- Honest note: the language model and embedding model are **pretrained**; our own training is the classifier and clustering.

## Slide 4 – APIs, keys and the `.env` file
- **LLM API (writes the answers):** OpenAI-compatible chat API. Variables are named `XAI_*` (made for Grok / xAI) but we point them at **Groq** with model `openai/gpt-oss-120b`. Any OpenAI-compatible provider works by changing two lines.
- **Tavily API:** live web search for Web / Both mode.
- **Embedding model:** downloaded once from Hugging Face, then runs locally and offline.
- **Optional:** Tesseract OCR (scanned PDFs and images).
- **`backend/.env` – secrets and settings, never uploaded to GitHub:**
  `XAI_API_KEY` · `XAI_BASE_URL` · `XAI_MODEL` · `TAVILY_API_KEY` · `DATABASE_URL` · `EMBEDDING_MODEL` · `CHUNK_SIZE` · `CHUNK_OVERLAP` · `TOP_K` · `SIMILARITY_THRESHOLD` · `MAX_UPLOAD_MB` · `RATE_LIMIT_PER_MINUTE` · `CORS_ORIGINS`
- Why `.env`: keys stay out of the code and out of Git; the front end never sees them.
- Safety: upload size limit, rate limiting, 8,000-character message limit, file-type check.

## Slide 5 – Real-life use, results, limits
- **Who uses it:** students (study notes, exam questions), lawyers and compliance teams (policies, contracts), real-estate and sales teams (brochures, price lists), HR (handbooks), researchers (papers).
- **Why it matters:** answers are grounded and cited → trustworthy; works on private files.
- **Results:** 57 automated tests pass (RAG, ML, API, extraction); tested in the browser: upload, chat with sources, web search, study tools, dark mode, mobile layout.
- **Limits (be honest):** needs an LLM API key and internet for answers; free API keys have daily limits; scanned images need Tesseract; the 6 GB of AI libraries means it runs locally or on a server with 2 GB+ RAM, not on serverless hosting.
- **Future:** user accounts, cloud hosting, more languages, voice input.
- **Close with a live demo:** upload a PDF → ask → click the source.

---

## Prompt to give Claude Design

> Create a 5-slide, 16:9 presentation for a university project demo. Style: modern, clean, minimal; soft light background with a lime-green accent (#84cc16) and near-black text; large headings, short bullets (max 6 per slide), generous white space, simple icons, one diagram on slide 2 and one table on slide 3. Do not invent facts; use only the content below. Add short speaker notes to each slide.
>
> Project: **IntelliRAG – AI-Powered Research & Document Intelligence.** An AI web app: upload documents (PDF, Word, PowerPoint, Excel, CSV, text, images), ask questions in plain language, and get answers with citations (file and page). Built with Python FastAPI, React, SQLite. Runs locally.
>
> **Slide 1 – What we built:** the problem (finding answers across many documents is slow; chatbots make things up), the solution (RAG: retrieval-augmented generation with cited answers), main screens (Dashboard, Chat, Documents, History), bonus project (Student Early-Warning Engine, KNN from scratch).
> **Slide 2 – How it works:** diagram of the pipeline: Upload → Extract text (OCR for images) → Chunk (800 characters, 120 overlap) → Embed (MiniLM, 384 dimensions) → Vector search (top 6) → Rerank (80% meaning, 20% keywords) → LLM → Cited answer. Three modes: Documents, Web, Both.
> **Slide 3 – AI and machine learning:** table: Deep learning = Sentence-Transformers all-MiniLM-L6-v2 on PyTorch (pretrained, inference only); Search = cosine similarity; Machine learning = TF-IDF with Logistic Regression and Naive Bayes, K-Means clustering, evaluation metrics (accuracy, precision, recall, F1, confusion matrix); Data science = NumPy, Pandas, Matplotlib, Seaborn, NLTK, spaCy; Original project = KNN in pure NumPy, ensemble, forecasting.
> **Slide 4 – APIs and the .env file:** LLM API (OpenAI-compatible; Groq, model openai/gpt-oss-120b; Grok/xAI-compatible variables named XAI_*); Tavily API for web search; Hugging Face for the embedding model download; optional Tesseract OCR. Show a `.env` card listing variable names only (no values): XAI_API_KEY, XAI_BASE_URL, XAI_MODEL, TAVILY_API_KEY, DATABASE_URL, EMBEDDING_MODEL, CHUNK_SIZE, TOP_K. Message: secrets live in .env, never in code or GitHub.
> **Slide 5 – Real life, results, limits:** uses (students, legal/compliance, real estate, HR, research); results (57 automated tests pass, browser-tested); limits (needs API key and internet, free keys have daily limits, scanned images need Tesseract, heavy AI libraries so it runs locally or on a 2 GB+ server); future (accounts, cloud hosting, more languages, voice); closing line "Live demo".
