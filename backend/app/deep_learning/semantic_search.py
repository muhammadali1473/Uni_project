"""Semantic search over stored chunk embeddings (dense retrieval) — used by the DL lab and by RAG."""
import time

import numpy as np
from sqlalchemy.orm import Session

from app.database.models import Chunk, Document
from app.services.embedding_service import get_embedding_service
from app.services.vector_store import get_vector_store


def semantic_search(db: Session, query: str, top_k: int = 5, threshold: float = 0.0,
                    document_ids: list[str] | None = None, category: str | None = None) -> dict:
    emb = get_embedding_service()
    t0 = time.perf_counter()
    qv = emb.encode([query])[0]
    t_embed = time.perf_counter() - t0

    allowed: set[int] | None = None
    if document_ids or category:
        q = db.query(Chunk.id).join(Document, Document.id == Chunk.document_id)
        if document_ids:
            q = q.filter(Chunk.document_id.in_(document_ids))
        if category:
            q = q.filter(Document.category == category)
        allowed = {r[0] for r in q.all()}

    t1 = time.perf_counter()
    hits = get_vector_store().search(qv, top_k, allowed)
    t_search = time.perf_counter() - t1
    hits = [(cid, s) for cid, s in hits if s >= threshold]
    chunks = {c.id: c for c in db.query(Chunk).filter(Chunk.id.in_([h[0] for h in hits])).all()} if hits else {}
    names = {d.id: d.filename for d in db.query(Document).filter(Document.id.in_({c.document_id for c in chunks.values()})).all()} if chunks else {}
    results = [{
        "chunk_id": cid, "score": round(s, 4), "document_id": chunks[cid].document_id,
        "filename": names.get(chunks[cid].document_id), "page": chunks[cid].page,
        "heading": chunks[cid].heading, "text": chunks[cid].text,
    } for cid, s in hits if cid in chunks]
    return {
        "query": query, "results": results, "model": emb.model_name, "dimension": emb.dimension,
        "query_embedding_first_8": np.round(qv[:8], 5).tolist(),
        "timings_ms": {"embed_query": round(t_embed * 1000, 1), "faiss_search": round(t_search * 1000, 2)},
        "index_vectors": get_vector_store().count,
    }
