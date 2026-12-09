"""End-to-end RAG pipeline: retrieve → (web search) → prompt → Grok (stream or complete) → cited answer."""
import logging
from typing import AsyncIterator

from sqlalchemy.orm import Session

from app.rag.citations import build_sources, build_web_sources
from app.rag.prompt_builder import build_messages
from app.services import grok_service, web_search_service
from app.services.retrieval_service import retrieve

logger = logging.getLogger(__name__)


async def prepare(db: Session, question: str, mode: str, history: list[dict], instructions: str | None,
                  style: str | None, top_k: int | None, threshold: float | None,
                  document_ids: list[str] | None, category: str | None) -> dict:
    """Do retrieval + optional web search and build the Grok messages. Returns everything the caller needs."""
    sources: list[dict] = []
    notes: list[str] = []
    retrieval_info: dict = {}
    web_info: dict = {"performed": False}

    if mode in ("document", "combined"):
        r = retrieve(db, question, top_k, threshold, document_ids, category)
        sources += build_sources(r["hits"])
        retrieval_info = {k: r[k] for k in ("candidates", "threshold", "top_k", "timings_ms")}
        if not r["hits"]:
            notes.append("No relevant passages were found in the uploaded documents for this question.")
    if mode in ("web", "combined"):
        web = await web_search_service.search(question)
        web_info = {"performed": web["performed"], "provider": web["provider"], "reason": web["reason"]}
        if web["performed"]:
            sources += build_web_sources(web["results"], start=len(sources) + 1)
        else:
            notes.append(f"Live web research was NOT performed: {web['reason']}")

    doc_sources = [s for s in sources if s["type"] == "document"]
    no_context = None
    if not sources:
        no_context = ("No sources are available. Tell the user plainly that the uploaded documents "
                      "(or web search) provided no information on this, and do not answer from memory as if it were sourced.")
    messages = build_messages(question, sources, mode, history, instructions, style, no_context)
    return {"messages": messages, "sources": sources, "notes": notes, "retrieval": retrieval_info,
            "web": web_info, "has_document_context": bool(doc_sources)}


async def answer(prep: dict) -> str:
    return await grok_service.complete(prep["messages"])


async def answer_stream(prep: dict) -> AsyncIterator[str]:
    async for tok in grok_service.stream(prep["messages"]):
        yield tok
