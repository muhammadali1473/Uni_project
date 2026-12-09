from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.database.connection import get_db
from app.database.models import Chunk
from app.deep_learning import semantic_search as ss
from app.deep_learning import transformer_embeddings as te
from app.schemas.api import SemanticSearchRequest
from app.services.vector_store import get_vector_store

router = APIRouter(prefix="/dl", tags=["deep-learning"])


@router.get("/models")
def models(db: Session = Depends(get_db)):
    info = te.model_info()
    info["processed_chunks"] = db.query(Chunk).filter(Chunk.embedding.isnot(None)).count()
    info["vector_store"] = get_vector_store().status()
    return info


@router.get("/embeddings")
def embeddings(text: list[str] = Query(..., min_length=1, max_length=10)):
    """Encode the given texts with the transformer and show real vector properties + pairwise cosine."""
    from app.machine_learning.similarity import semantic_similarity

    out = te.embed_demo(text)
    if len(text) > 1:
        out["pairwise_cosine"] = semantic_similarity(text)["matrix"]
    return out


@router.get("/tokenize")
def tokenize(text: str = Query(..., min_length=1, max_length=2000)):
    return te.tokenizer_demo(text)


@router.post("/search")
def search(req: SemanticSearchRequest, db: Session = Depends(get_db)):
    return ss.semantic_search(db, req.query, req.top_k, req.threshold, req.document_ids, req.category)
