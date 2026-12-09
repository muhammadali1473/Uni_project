import io
import json
import logging

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.data_science import visualization as viz
from app.data_science.preprocessing import preprocess_for_ml
from app.database.connection import get_db
from app.database.models import Chunk, ClassificationResult, Document, ModelRun, TrainingExample
from app.machine_learning import classifier, clustering
from app.machine_learning.similarity import compare_texts
from app.schemas.api import ClassifyRequest, ClusterRequest, LabelRequest, SimilarityRequest

router = APIRouter(prefix="/ml", tags=["machine-learning"])
logger = logging.getLogger(__name__)


def _last_cluster_path():
    return get_settings().model_dir / "last_clusters.json"


@router.get("/categories")
def categories():
    return {"categories": classifier.CATEGORIES, "algorithms": classifier.ALGORITHMS}


# ---------- labelled data ----------
@router.post("/labels")
def add_label(req: LabelRequest, db: Session = Depends(get_db)):
    if req.label not in classifier.CATEGORIES:
        raise HTTPException(422, f"Label must be one of {classifier.CATEGORIES}")
    if req.document_id:
        d = db.get(Document, req.document_id)
        if not d or d.status != "processed":
            raise HTTPException(404, "Processed document not found")
        d.user_label = req.label
        db.query(TrainingExample).filter(TrainingExample.document_id == d.id).delete()
        ex = TrainingExample(text=d.extracted_text[:20000], label=req.label, source="document", document_id=d.id)
    elif req.text and len(req.text.split()) >= 5:
        ex = TrainingExample(text=req.text[:20000], label=req.label, source="manual")
    else:
        raise HTTPException(422, "Provide document_id, or text with at least 5 words.")
    db.add(ex)
    db.commit()
    return {"id": ex.id, "label": ex.label, "source": ex.source}


@router.get("/labels")
def list_labels(db: Session = Depends(get_db)):
    rows = db.query(TrainingExample).order_by(TrainingExample.id.desc()).limit(500).all()
    counts: dict[str, int] = {}
    for (lbl,) in db.query(TrainingExample.label).all():
        counts[lbl] = counts.get(lbl, 0) + 1
    return {"total": sum(counts.values()), "class_counts": counts, "examples": [
        {"id": r.id, "label": r.label, "source": r.source, "document_id": r.document_id,
         "preview": r.text[:160]} for r in rows]}


@router.delete("/labels/{lid}")
def delete_label(lid: int, db: Session = Depends(get_db)):
    r = db.get(TrainingExample, lid)
    if not r:
        raise HTTPException(404, "Not found")
    if r.document_id:
        d = db.get(Document, r.document_id)
        if d:
            d.user_label = None
    db.delete(r)
    db.commit()
    return {"deleted": lid}


@router.post("/labels/import")
async def import_labels(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """CSV with columns `text,label`. Rows with unknown labels are skipped and reported."""
    try:
        df = pd.read_csv(io.BytesIO(await file.read()))
    except Exception as e:
        raise HTTPException(422, f"Could not read CSV: {e}")
    if not {"text", "label"} <= set(df.columns):
        raise HTTPException(422, "CSV must have 'text' and 'label' columns.")
    added, skipped = 0, 0
    for text, label in zip(df["text"].astype(str), df["label"].astype(str)):
        if label in classifier.CATEGORIES and len(text.split()) >= 5:
            db.add(TrainingExample(text=text[:20000], label=label, source="csv_import"))
            added += 1
        else:
            skipped += 1
    db.commit()
    return {"added": added, "skipped": skipped, "valid_labels": classifier.CATEGORIES}


# ---------- training / prediction ----------
@router.post("/train")
def train(db: Session = Depends(get_db)):
    rows = db.query(TrainingExample).all()
    try:
        res = classifier.train([(r.text, r.label) for r in rows])
    except ValueError as e:
        raise HTTPException(422, str(e))
    for algo, r in res["algorithms"].items():
        db.add(ModelRun(kind="classifier", algorithm=algo, n_samples=res["n_samples"], metrics=r["metrics"]))
    db.commit()
    return res


@router.post("/benchmark")
def benchmark(db: Session = Depends(get_db)):
    try:
        res = classifier.train_benchmark()
    except (RuntimeError, ValueError) as e:
        raise HTTPException(503, str(e))
    for algo, r in res["algorithms"].items():
        db.add(ModelRun(kind="classifier-benchmark", algorithm=algo, n_samples=res["n_samples"], metrics=r["metrics"]))
    db.commit()
    return res


@router.post("/classify")
def classify(req: ClassifyRequest, db: Session = Depends(get_db)):
    doc = None
    if req.document_id:
        doc = db.get(Document, req.document_id)
        if not doc or doc.status != "processed":
            raise HTTPException(404, "Processed document not found")
        text = doc.extracted_text[:20000]
    elif req.text:
        text = req.text
    else:
        raise HTTPException(422, "Provide text or document_id")
    try:
        res = classifier.predict(text, req.algorithm)
    except LookupError as e:
        raise HTTPException(409, str(e))
    db.add(ClassificationResult(document_id=req.document_id, model_name=res["algorithm"], label=res["label"],
                                confidence=res["confidence"], probabilities=res["probabilities"]))
    if doc:
        doc.predicted_label, doc.predicted_confidence = res["label"], res["confidence"]
    db.commit()
    return res


@router.get("/status")
def status(db: Session = Depends(get_db)):
    return {"user_models": classifier.model_status("user"), "benchmark_models": classifier.model_status("benchmark"),
            "labelled_examples": db.query(TrainingExample).count(), "min_required": classifier.MIN_TOTAL}


# ---------- clustering ----------
def _chunk_matrix(db: Session, document_ids: list[str] | None):
    q = db.query(Chunk).filter(Chunk.embedding.isnot(None))
    if document_ids:
        q = q.filter(Chunk.document_id.in_(document_ids))
    chunks = q.order_by(Chunk.id).all()
    X = np.vstack([np.frombuffer(c.embedding, dtype="float32") for c in chunks]) if chunks else np.zeros((0, 1))
    return chunks, X


@router.post("/cluster")
def cluster(req: ClusterRequest, db: Session = Depends(get_db)):
    chunks, X = _chunk_matrix(db, req.document_ids)
    try:
        res = clustering.cluster_chunks(X, [c.text for c in chunks], req.k)
    except ValueError as e:
        raise HTTPException(422, str(e))
    names = {d.id: d.filename for d in db.query(Document).all()}
    for c, lbl in zip(chunks, res["labels"]):
        c.cluster_id = int(lbl)
    for cl in res["clusters"]:
        cl["related_sections"] = [{"chunk_id": chunks[i].id, "filename": names.get(chunks[i].document_id),
                                   "page": chunks[i].page, "text": chunks[i].text[:300]}
                                  for i in cl.pop("representative_indices")]
        members = [chunks[i] for i, l in enumerate(res["labels"]) if l == cl["cluster_id"]]
        by_doc: dict[str, int] = {}
        for m in members:
            by_doc[names.get(m.document_id, "?")] = by_doc.get(names.get(m.document_id, "?"), 0) + 1
        cl["documents"] = by_doc
    res["chunk_ids"] = [c.id for c in chunks]
    db.add(ModelRun(kind="kmeans", algorithm="KMeans", n_samples=len(chunks),
                    metrics={"k": res["k"], "silhouette": res["silhouette"], "inertia": res["inertia"]}))
    db.commit()
    _last_cluster_path().write_text(json.dumps(res))
    return res


@router.get("/clusters")
def last_clusters():
    p = _last_cluster_path()
    if not p.exists():
        return {"available": False, "reason": "Run clustering first."}
    return {"available": True, **json.loads(p.read_text())}


@router.get("/clusters/{cluster_id}/chunks")
def cluster_chunks(cluster_id: int, db: Session = Depends(get_db)):
    rows = db.query(Chunk, Document.filename).join(Document, Document.id == Chunk.document_id) \
        .filter(Chunk.cluster_id == cluster_id).limit(100).all()
    return {"cluster_id": cluster_id, "chunks": [{"chunk_id": c.id, "filename": f, "page": c.page, "text": c.text}
                                                 for c, f in rows]}


# ---------- similarity ----------
@router.post("/similarity")
def similarity(req: SimilarityRequest, db: Session = Depends(get_db)):
    if req.document_ids:
        docs = db.query(Document).filter(Document.id.in_(req.document_ids), Document.status == "processed").all()
        named = {d.filename: d.extracted_text[:60000] for d in docs}
    elif req.texts:
        named = {f"Text {i + 1}": t for i, t in enumerate(req.texts)}
    else:
        raise HTTPException(422, "Provide document_ids or texts")
    if len(named) < 2:
        raise HTTPException(422, "Need at least two items to compare")
    res = compare_texts(named, req.method)
    names = res["names"]
    for key in ("tfidf", "semantic"):
        if key in res:
            res[key]["heatmap_png_base64"] = viz.heatmap(np.array(res[key]["matrix"]), names, names,
                                                         f"{key.upper()} cosine similarity", vmin=0, vmax=1)["image_base64"]
    return res


# ---------- evaluation ----------
@router.get("/evaluation")
def evaluation():
    out = {}
    for scope in ("user", "benchmark"):
        models = {}
        for algo, st in classifier.model_status(scope).items():
            if st is None:
                models[algo] = None
                continue
            m = st["metrics"]
            entry = {**st}
            if m.get("confusion_matrix"):
                entry["confusion_matrix_png_base64"] = viz.confusion_heatmap(
                    m["confusion_matrix"], m["labels"], f"Confusion matrix — {classifier.ALGORITHMS[algo]}")["image_base64"]
                entry["per_class_png_base64"] = viz.metrics_bars(m["classification_report"])["image_base64"]
            models[algo] = entry
        out[scope] = models
    out["note"] = ("Metrics are computed from real predictions on held-out/cross-validated labelled data. "
                   "'user' = your labelled documents; 'benchmark' = public 20 Newsgroups dataset.")
    return out


@router.get("/tfidf/{doc_id}")
def tfidf_terms(doc_id: str, top_n: int = 15, db: Session = Depends(get_db)):
    """TF-IDF demo: highest-weight terms of one document relative to the rest of the corpus."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    docs = db.query(Document).filter(Document.status == "processed").all()
    ids = [d.id for d in docs]
    if doc_id not in ids:
        raise HTTPException(404, "Processed document not found")
    vec = TfidfVectorizer(preprocessor=preprocess_for_ml, sublinear_tf=True, ngram_range=(1, 2), max_features=20000)
    X = vec.fit_transform([d.extracted_text[:60000] for d in docs])
    row = X[ids.index(doc_id)].toarray().ravel()
    terms = np.array(vec.get_feature_names_out())
    top = np.argsort(row)[::-1][:top_n]
    return {"document_id": doc_id, "corpus_documents": len(docs), "vocabulary_size": int(X.shape[1]),
            "terms": [{"term": str(terms[i]), "tfidf": round(float(row[i]), 4)} for i in top if row[i] > 0]}
