import logging
import time
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import analytics, chat, data, dl, documents, ml, research
from app.core.config import get_settings
from app.core.security import rate_limiter, verify_api_key
from app.database.connection import init_db

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("intellirag")
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    from app.services.embedding_service import get_embedding_service
    from app.services.vector_store import sync_index_with_db

    get_embedding_service()  # load the model at startup so the first upload isn't slow

    logger.info("Vector index sync: %s", sync_index_with_db())
    yield


app = FastAPI(title="IntelliRAG API", version="1.0.0", lifespan=lifespan,
              description="AI-powered research & document intelligence: RAG, ML, DL and data science.")

app.add_middleware(CORSMiddleware, allow_origins=settings.cors_list, allow_origin_regex=r"https://.*\.vercel\.app",
                   allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def limit_and_log(request: Request, call_next):
    client = request.client.host if request.client else "unknown"
    if request.url.path.startswith("/api") and not rate_limiter.check(client, settings.rate_limit_per_minute):
        return JSONResponse({"detail": "Rate limit exceeded. Try again shortly."}, status_code=429)
    t0 = time.perf_counter()
    response = await call_next(request)
    logger.info("%s %s -> %s (%.0f ms)", request.method, request.url.path, response.status_code,
                (time.perf_counter() - t0) * 1000)
    return response


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s", request.url.path)
    return JSONResponse({"detail": "Internal server error"}, status_code=500)


@app.exception_handler(RequestValidationError)
async def validation(request: Request, exc: RequestValidationError):
    return JSONResponse({"detail": "Invalid request", "errors": exc.errors()[:5]}, status_code=422)


for r in (documents, chat, research, analytics, ml, dl, data):
    app.include_router(r.router, prefix="/api", dependencies=[Depends(verify_api_key)])


@app.get("/api/health", tags=["system"])
def health():
    from app.services import grok_service, ocr_service, web_search_service
    from app.services.vector_store import get_vector_store

    return {"status": "ok", "app": settings.app_name, "environment": settings.environment,
            "grok_configured": grok_service.is_configured(), "grok_model": settings.xai_model,
            "web_search_configured": web_search_service.is_configured(),
            "ocr": ocr_service.ocr_status(), "embedding_model": settings.embedding_model,
            "vector_store": get_vector_store().status(),
            "database": settings.normalized_database_url.split(":")[0]}


# Serve the built React app from the same port (run `npm run build` in frontend/, done by run.py).
_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if _DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    async def spa(path: str):
        file = (_DIST / path).resolve()
        if path and file.is_file() and _DIST in file.parents:
            return FileResponse(file)
        return FileResponse(_DIST / "index.html", headers={"Cache-Control": "no-cache"})
