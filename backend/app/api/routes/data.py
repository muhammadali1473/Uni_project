import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.data_science import dataframe_manager as dfm
from app.data_science import numpy_operations as npo
from app.data_science import preprocessing, statistical_analysis, visualization as viz
from app.database.connection import get_db
from app.database.models import Chunk, Document
from app.schemas.api import MatrixOpsRequest, PreprocessRequest, VectorOpsRequest

router = APIRouter(prefix="/data", tags=["data-science"])


@router.get("/overview")
def overview(db: Session = Depends(get_db)):
    ddf, cdf = dfm.documents_df(db), dfm.chunks_df(db, include_text=False)
    return {"documents": dfm.summarise(ddf), "chunks": dfm.summarise(cdf),
            "statistics": statistical_analysis.corpus_statistics(ddf)}


@router.get("/dataset")
def dataset(table: str = Query("documents", pattern="^(documents|chunks)$"), q: str | None = None,
            column: str | None = None, value: str | None = None, limit: int = 200, offset: int = 0,
            clean: bool = False, db: Session = Depends(get_db)):
    df = dfm.documents_df(db) if table == "documents" else dfm.chunks_df(db)
    log = None
    if clean and table == "documents":
        df, log = dfm.clean_documents_df(df)
    df = dfm.search_filter(df, q, column, value)
    total = len(df)
    return {"table": table, "total": total, "columns": list(df.columns), "cleaning_log": log,
            "rows": dfm.to_records(df.iloc[offset:offset + limit])}


@router.get("/export")
def export(table: str = Query("documents", pattern="^(documents|chunks)$"), fmt: str = Query("csv", pattern="^(csv|xlsx)$"),
           db: Session = Depends(get_db)):
    df = dfm.documents_df(db) if table == "documents" else dfm.chunks_df(db)
    data, mime, ext = dfm.export_bytes(df, fmt)
    return Response(data, media_type=mime, headers={"Content-Disposition": f'attachment; filename="{table}.{ext}"'})


@router.post("/preprocess")
def preprocess(req: PreprocessRequest, db: Session = Depends(get_db)):
    if req.document_id:
        d = db.get(Document, req.document_id)
        if not d:
            raise HTTPException(404, "Document not found")
        text = d.extracted_text[:30000]
    elif req.text:
        text = req.text
    else:
        raise HTTPException(422, "Provide text or document_id")
    return preprocessing.preprocess_report(text)


@router.get("/visualizations")
def visualizations(theme: str = Query("dark", pattern="^(dark|light)$"), db: Session = Depends(get_db)):
    dark = theme == "dark"
    ddf, cdf = dfm.documents_df(db), dfm.chunks_df(db, include_text=False)
    figs = []
    if not ddf.empty:
        figs.append(viz.bar_counts(ddf["file_type"].value_counts(), "Documents by file type", "documents", dark))
        figs.append(viz.bar_counts(ddf["category"].value_counts(), "Documents by category", "documents", dark))
        figs.append(viz.histogram(ddf["words"], "Word-count distribution", "words per document", dark))
        corr = statistical_analysis.correlation_frame(ddf)
        if corr.shape[0] >= 2:
            figs.append(viz.heatmap(corr.values, list(corr.columns), list(corr.index),
                                    "Correlation of document features (Pearson)", cmap="vlag", dark=dark, vmin=-1, vmax=1))
        lbl = ddf["predicted_label"].dropna()
        if not lbl.empty:
            figs.append(viz.bar_counts(lbl.value_counts(), "ML-predicted document topics", "documents", dark))
    if not cdf.empty:
        figs.append(viz.bar_counts(cdf.groupby("filename").size().sort_values(ascending=False).head(15),
                                   "Chunks per document", "chunks", dark))
        cl = cdf["cluster_id"].dropna()
        if not cl.empty:
            figs.append(viz.bar_counts(cl.astype(int).map(lambda i: f"Cluster {i}").value_counts(),
                                       "Topic-cluster sizes (K-Means)", "chunks", dark))
    return {"figures": figs, "note": "Rendered server-side with Matplotlib and Seaborn from the live database."
            if figs else "Upload documents to generate visualisations."}


@router.get("/cluster-plot")
def cluster_plot(theme: str = Query("dark", pattern="^(dark|light)$")):
    import json

    from app.api.routes.ml import _last_cluster_path

    p = _last_cluster_path()
    if not p.exists():
        raise HTTPException(404, "Run clustering first.")
    res = json.loads(p.read_text())
    return viz.cluster_scatter(np.array(res["pca_coords"]), res["labels"], dark=theme == "dark")


# ---------- NumPy laboratory ----------
@router.post("/numpy/vector")
def numpy_vector(req: VectorOpsRequest):
    try:
        return npo.vector_ops(req.a, req.b)
    except ValueError as e:
        raise HTTPException(422, str(e))


@router.post("/numpy/matrix")
def numpy_matrix(req: MatrixOpsRequest):
    try:
        return npo.matrix_ops(req.a, req.b)
    except (ValueError, np.linalg.LinAlgError) as e:
        raise HTTPException(422, str(e))


@router.get("/numpy/embeddings")
def numpy_embeddings(db: Session = Depends(get_db)):
    """NumPy statistics + PCA variance over the real stored chunk-embedding matrix."""
    rows = db.query(Chunk.embedding).filter(Chunk.embedding.isnot(None)).all()
    if not rows:
        raise HTTPException(404, "No embeddings yet — upload and process a document.")
    E = np.vstack([np.frombuffer(r[0], dtype="float32") for r in rows])
    out = {"statistics": npo.embedding_statistics(E)}
    if len(E) >= 2:
        out["pca"] = npo.pca_variance(E)
    return out
