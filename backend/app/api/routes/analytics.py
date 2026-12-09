from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.connection import get_db
from app.database.models import Chunk, ClassificationResult, Conversation, Document, Message, ModelRun, TrainingExample
from app.machine_learning import classifier
from app.services import grok_service, ocr_service, web_search_service
from app.services.vector_store import get_vector_store
from app.utils.timefmt import iso

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("/dashboard")
def dashboard(db: Session = Depends(get_db)):
    s = get_settings()
    by_status = dict(db.query(Document.status, func.count()).group_by(Document.status).all())
    by_type = dict(db.query(Document.file_type, func.count()).group_by(Document.file_type).all())
    by_cat = dict(db.query(Document.category, func.count()).group_by(Document.category).all())
    by_label = dict(db.query(Document.predicted_label, func.count()).filter(Document.predicted_label.isnot(None))
                    .group_by(Document.predicted_label).all())
    clusters = dict(db.query(Chunk.cluster_id, func.count()).filter(Chunk.cluster_id.isnot(None))
                    .group_by(Chunk.cluster_id).all())
    since = datetime.now(timezone.utc) - timedelta(days=14)
    uploads = db.query(func.date(Document.created_at), func.count()).filter(Document.created_at >= since) \
        .group_by(func.date(Document.created_at)).order_by(func.date(Document.created_at)).all()
    recent = db.query(Conversation).order_by(Conversation.updated_at.desc()).limit(6).all()
    return {
        "total_documents": sum(by_status.values()),
        "processed_documents": by_status.get("processed", 0),
        "failed_documents": by_status.get("failed", 0),
        "processing_documents": by_status.get("processing", 0) + by_status.get("queued", 0),
        "total_chunks": db.query(Chunk).count(),
        "total_words": int(db.query(func.coalesce(func.sum(Document.word_count), 0)).scalar()),
        "by_file_type": by_type, "by_category": by_cat,
        "uploads_per_day": [{"date": str(d), "count": c} for d, c in uploads],
        "embedding_model": s.embedding_model,
        "vector_store": get_vector_store().status(),
        "ml": {
            "classifications_run": db.query(ClassificationResult).count(),
            "predicted_topics": by_label,
            "labelled_examples": db.query(TrainingExample).count(),
            "trained_models": {k: (v is not None) for k, v in classifier.model_status().items()},
            "training_runs": db.query(ModelRun).count(),
        },
        "topic_clusters": {f"Cluster {k}": v for k, v in sorted(clusters.items())},
        "conversations": db.query(Conversation).count(),
        "messages": db.query(Message).count(),
        "recent_conversations": [{"id": c.id, "title": c.title, "mode": c.mode,
                                  "updated_at": iso(c.updated_at)} for c in recent],
        "integrations": {"grok": grok_service.is_configured(), "grok_model": s.xai_model,
                         "web_search": web_search_service.is_configured(), "ocr": ocr_service.ocr_status()},
    }
