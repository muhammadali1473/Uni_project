"""Retrieval: embed question → FAISS top-N → threshold → rerank. Supports multi-document & metadata filters."""
import re

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.deep_learning.semantic_search import semantic_search
from app.rag.reranker import rerank


_ITEM = re.compile(r"^\s*(?:\d{1,2}[.)]|[-*•])\s+(.+)$")


def split_questions(text: str, max_parts: int = 12) -> list[str]:
    """A message holding several questions (numbered/bulleted lines, or several '?') -> the separate questions.
    One embedding of the whole blob matches none of them well, so each is searched on its own."""
    items = [m.group(1).strip() for line in text.splitlines() if (m := _ITEM.match(line))]
    if len(items) < 2:
        items = [q.strip() for q in re.findall(r"[^?]+\?", text.replace("\n", " ")) if len(q.strip()) > 8]
    return items[:max_parts] if len(items) >= 2 else []


def retrieve(db: Session, query: str, top_k: int | None = None, threshold: float | None = None,
             document_ids: list[str] | None = None, category: str | None = None) -> dict:
    parts = split_questions(query)
    if not parts:
        return _retrieve_one(db, query, top_k, threshold, document_ids, category)
    k = top_k or get_settings().top_k
    per = max(2, min(k, 4))  # a few passages per question; the model then sees all of them
    merged: dict[int, dict] = {}
    runs = [_retrieve_one(db, q, per, threshold, document_ids, category) for q in parts]
    for q, r in zip(parts, runs):
        for h in r["hits"]:
            merged.setdefault(h["chunk_id"], {**h, "for_question": q})
    hits = list(merged.values())[: max(k, per * len(parts))]
    return {"hits": hits, "candidates": sum(r["candidates"] for r in runs), "threshold": runs[0]["threshold"],
            "top_k": len(hits), "timings_ms": runs[0]["timings_ms"], "sub_questions": len(parts)}


def _retrieve_one(db: Session, query: str, top_k: int | None = None, threshold: float | None = None,
                  document_ids: list[str] | None = None, category: str | None = None) -> dict:
    s = get_settings()
    k = top_k or s.top_k
    thr = s.similarity_threshold if threshold is None else threshold
    # over-fetch so reranking/diversification has candidates to choose from
    res = semantic_search(db, query, top_k=max(k * 3, 12), threshold=thr, document_ids=document_ids, category=category)
    candidates = res["results"]
    n_docs = len({h["document_id"] for h in candidates})
    cap = max(2, k // 2 + 1) if n_docs > 1 else None  # multi-document diversification
    final = rerank(query, candidates, k, per_doc_cap=cap)
    return {"hits": final, "candidates": len(candidates), "threshold": thr, "top_k": k, "timings_ms": res["timings_ms"]}
