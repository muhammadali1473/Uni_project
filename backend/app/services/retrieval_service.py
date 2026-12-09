"""Retrieval: embed question → FAISS top-N → threshold → rerank. Supports multi-document & metadata filters."""
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.deep_learning.semantic_search import semantic_search
from app.rag.reranker import rerank


def retrieve(db: Session, query: str, top_k: int | None = None, threshold: float | None = None,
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
