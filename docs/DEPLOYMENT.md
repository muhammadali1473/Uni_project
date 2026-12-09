# Deployment Guide

## Local

```powershell
python run.py     # from the project root: sets up, builds React, serves everything on :8000
```

**Tesseract OCR (optional):** install from https://github.com/UB-Mannheim/tesseract/wiki; if it is not on `PATH`, set `TESSERACT_CMD`.
The first start downloads the `all-MiniLM-L6-v2` model (~90 MB) and NLTK corpora.

## Backend on Render

1. Push the repo to GitHub.
2. Render → **New → Blueprint** → select the repo (`render.yaml` is at the root). It creates the web service, a PostgreSQL database and a persistent disk mounted at `/var/data`.
3. In the service **Environment** tab set `XAI_API_KEY` and optionally `TAVILY_API_KEY`.
4. Use at least the **Starter** plan (PyTorch + embeddings exceed 512 MB RAM).
5. Verify `https://<service>.onrender.com/api/health`.

`DATABASE_URL` from Render (`postgres://…`) is converted automatically to the SQLAlchemy+psycopg URL.
Because `DATA_DIR=/var/data` is on the persistent disk, uploads, the FAISS index and trained models survive redeploys.
For object storage in production, replace the `upload_dir` writes in `api/routes/documents.py` with an S3-compatible client.

## Checklist

- [ ] `/api/health` shows `grok_configured: true`
- [ ] Streamlit app's `INTELLIRAG_API` points at the backend URL
- [ ] Persistent disk attached, `DATA_DIR=/var/data`
- [ ] Upload a document → status becomes `processed`
