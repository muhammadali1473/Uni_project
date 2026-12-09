import logging
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import safe_filename
from app.database.connection import get_db
from app.database.models import Chunk, ClassificationResult, Document
from app.machine_learning.similarity import compare_texts
from app.schemas.api import CompareRequest, DocumentPatch, QuestionRequest, SummarizeRequest
from app.services import document_intelligence as di
from app.services import grok_service
from app.services.document_processor import process_document
from app.services.vector_store import get_vector_store
from app.utils.timefmt import iso

router = APIRouter(prefix="/documents", tags=["documents"])
logger = logging.getLogger(__name__)

PREVIEW_CHARS = 1500


def doc_summary(d: Document) -> dict:
    return {
        "id": d.id, "filename": d.filename, "file_type": d.file_type, "size_bytes": d.size_bytes,
        "category": d.category, "status": d.status, "progress": d.progress, "error": d.error,
        "page_count": d.page_count, "word_count": d.word_count, "used_ocr": d.used_ocr,
        "predicted_label": d.predicted_label, "predicted_confidence": d.predicted_confidence,
        "user_label": d.user_label,
        "created_at": iso(d.created_at),
        "processed_at": iso(d.processed_at),
        "preview": (d.extracted_text or "")[:PREVIEW_CHARS],
    }


@router.post("/upload")
async def upload(background: BackgroundTasks, files: list[UploadFile] = File(...),
                 category: str = Query("Uncategorized"), db: Session = Depends(get_db)):
    s = get_settings()
    max_bytes = s.max_upload_mb * 1024 * 1024
    accepted, rejected = [], []
    for f in files:
        name = safe_filename(f.filename or "file")
        ext = Path(name).suffix.lower().lstrip(".")
        if ext not in s.extension_set:
            rejected.append({"filename": name, "reason": f"Unsupported file type .{ext}"})
            continue
        data = await f.read(max_bytes + 1)
        if len(data) > max_bytes:
            rejected.append({"filename": name, "reason": f"Larger than {s.max_upload_mb} MB"})
            continue
        if not data:
            rejected.append({"filename": name, "reason": "Empty file"})
            continue
        doc = Document(filename=name, file_type=ext, size_bytes=len(data), category=category, stored_path="")
        db.add(doc)
        db.flush()
        path = s.upload_dir / f"{doc.id}_{name}"
        path.write_bytes(data)
        doc.stored_path = str(path)
        db.commit()
        background.add_task(process_document, doc.id)
        accepted.append(doc_summary(doc))
    return {"accepted": accepted, "rejected": rejected}


@router.get("")
def list_documents(q: str | None = None, status: str | None = None, category: str | None = None,
                   file_type: str | None = None, db: Session = Depends(get_db)):
    query = db.query(Document)
    if q:
        query = query.filter(Document.filename.ilike(f"%{q}%"))
    if status:
        query = query.filter(Document.status == status)
    if category:
        query = query.filter(Document.category == category)
    if file_type:
        query = query.filter(Document.file_type == file_type.lower())
    docs = query.order_by(Document.created_at.desc()).all()
    return {"total": len(docs), "documents": [doc_summary(d) for d in docs]}


@router.post("/summarize")
async def summarize(req: SummarizeRequest, db: Session = Depends(get_db)):
    try:
        return await di.summarize(db, req.document_ids, req.format, req.instructions)
    except LookupError as e:
        raise HTTPException(404, str(e))
    except grok_service.GrokError as e:
        raise HTTPException(502, str(e))


@router.post("/compare")
async def compare(req: CompareRequest, db: Session = Depends(get_db)):
    docs = db.query(Document).filter(Document.id.in_(req.document_ids), Document.status == "processed").all()
    if len(docs) < 2:
        raise HTTPException(404, "Need at least two processed documents to compare.")
    named = {d.filename: d.extracted_text[:60000] for d in docs}
    result = compare_texts(named, req.method)  # real TF-IDF / semantic similarity scores
    result["explanation"] = None
    if req.explain:
        if grok_service.is_configured():
            try:
                text, _ = di.gather_text(db, [d.id for d in docs], 18000)
                pairs = "\n".join(f"- {p['a']} vs {p['b']}: " + ", ".join(
                    f"{k}={p[k]}" for k in ("tfidf_cosine", "semantic_cosine") if k in p) for p in result["pairs"])
                result["explanation"] = await grok_service.complete([
                    {"role": "system", "content": "Compare the documents using only the supplied text and the measured similarity scores. Use Markdown."},
                    {"role": "user", "content": f"Measured similarity scores:\n{pairs}\n\nDocuments:\n{text}\n\nExplain similarities and differences."}])
            except grok_service.GrokError as e:
                result["explanation_error"] = str(e)
        else:
            result["explanation_error"] = "Grok is not configured (XAI_API_KEY); showing measured scores only."
    return result


@router.post("/generate-questions")
async def generate_questions(req: QuestionRequest, db: Session = Depends(get_db)):
    try:
        return await di.generate_questions(db, req.document_ids, req.kind, req.count, req.difficulty)
    except LookupError as e:
        raise HTTPException(404, str(e))
    except grok_service.GrokError as e:
        raise HTTPException(502, str(e))


@router.get("/{doc_id}")
def get_document(doc_id: str, db: Session = Depends(get_db)):
    d = db.get(Document, doc_id)
    if not d:
        raise HTTPException(404, "Document not found")
    chunks = db.query(Chunk).filter(Chunk.document_id == doc_id).order_by(Chunk.chunk_index).all()
    out = doc_summary(d)
    out.update({
        "extracted_text": d.extracted_text, "headings": d.headings, "tables": d.tables, "metadata": d.doc_metadata,
        "chunks": [{"id": c.id, "index": c.chunk_index, "page": c.page, "heading": c.heading,
                    "tokens": c.token_count, "cluster_id": c.cluster_id, "text": c.text} for c in chunks],
    })
    return out


@router.get("/{doc_id}/file")
def get_file(doc_id: str, download: bool = Query(False), db: Session = Depends(get_db)):
    """Opens in the browser tab by default (PDFs, images, text); ?download=1 forces a download."""
    d = db.get(Document, doc_id)
    if not d or not d.file_path.exists():
        raise HTTPException(404, "File not found")
    return FileResponse(d.file_path, filename=d.filename,
                        content_disposition_type="attachment" if download else "inline")


@router.patch("/{doc_id}")
def patch_document(doc_id: str, body: DocumentPatch, db: Session = Depends(get_db)):
    d = db.get(Document, doc_id)
    if not d:
        raise HTTPException(404, "Document not found")
    if body.category is not None:
        d.category = body.category[:64]
    if body.user_label is not None:
        d.user_label = body.user_label[:64] or None
    db.commit()
    return doc_summary(d)


@router.post("/{doc_id}/reprocess")
def reprocess(doc_id: str, background: BackgroundTasks, db: Session = Depends(get_db)):
    d = db.get(Document, doc_id)
    if not d:
        raise HTTPException(404, "Document not found")
    _purge_vectors(db, d)
    db.query(Chunk).filter(Chunk.document_id == doc_id).delete()
    d.status, d.progress, d.error = "queued", 0, None
    db.commit()
    background.add_task(process_document, doc_id)
    return doc_summary(d)


def _purge_vectors(db: Session, d: Document) -> int:
    ids = [r[0] for r in db.query(Chunk.id).filter(Chunk.document_id == d.id).all()]
    return get_vector_store().remove(ids)


@router.delete("/{doc_id}")
def delete_document(doc_id: str, db: Session = Depends(get_db)):
    d = db.get(Document, doc_id)
    if not d:
        raise HTTPException(404, "Document not found")
    removed = _purge_vectors(db, d)
    db.query(ClassificationResult).filter(ClassificationResult.document_id == doc_id).delete()
    path = d.file_path
    db.delete(d)  # cascades to chunks
    db.commit()
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not delete file %s", path)
    return {"deleted": doc_id, "vectors_removed": removed}
