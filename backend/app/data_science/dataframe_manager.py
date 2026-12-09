"""Pandas layer: builds DataFrames from the database, cleans them, summarises and exports them."""
import io

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.database.models import Chunk, Document


def documents_df(db: Session) -> pd.DataFrame:
    rows = db.query(Document).all()
    df = pd.DataFrame([{
        "id": d.id, "filename": d.filename, "file_type": d.file_type, "category": d.category,
        "status": d.status, "size_kb": round(d.size_bytes / 1024, 1), "pages": d.page_count,
        "words": d.word_count, "used_ocr": d.used_ocr,
        "predicted_label": d.predicted_label, "confidence": d.predicted_confidence,
        "user_label": d.user_label, "uploaded_at": d.created_at,
        "author": (d.doc_metadata or {}).get("author"), "title": (d.doc_metadata or {}).get("title"),
    } for d in rows])
    if df.empty:
        return df
    df["uploaded_at"] = pd.to_datetime(df["uploaded_at"], utc=True)
    df["words_per_page"] = (df["words"] / df["pages"].replace(0, np.nan)).round(1)
    return df


def chunks_df(db: Session, include_text: bool = True) -> pd.DataFrame:
    q = db.query(Chunk, Document.filename).join(Document, Document.id == Chunk.document_id)
    rows = [{
        "chunk_id": c.id, "document_id": c.document_id, "filename": fn, "chunk_index": c.chunk_index,
        "page": c.page, "heading": c.heading, "chars": c.char_count, "tokens": c.token_count,
        "cluster_id": c.cluster_id, **({"text": c.text} if include_text else {}),
    } for c, fn in q.all()]
    return pd.DataFrame(rows)


def clean_documents_df(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Standard cleaning steps; returns the cleaned frame and a log of what was changed."""
    log = {"rows_before": len(df)}
    if df.empty:
        return df, log
    df = df.drop_duplicates(subset=["filename", "size_kb"])
    log["duplicates_removed"] = log["rows_before"] - len(df)
    log["missing_values"] = {c: int(n) for c, n in df.isna().sum().items() if n}
    for col in ("category", "predicted_label", "user_label"):
        if col in df:
            df[col] = df[col].fillna("Unlabelled")
    log["rows_after"] = len(df)
    return df, log


def summarise(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"rows": 0, "columns": [], "describe": {}, "dtypes": {}, "missing": {}}
    desc = df.describe(include=[np.number]).round(3)
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing": {c: int(n) for c, n in df.isna().sum().items()},
        "describe": desc.to_dict() if not desc.empty else {},
    }


def to_records(df: pd.DataFrame) -> list[dict]:
    """JSON-safe records (NaN → None, timestamps → ISO strings)."""
    if df.empty:
        return []
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d %H:%M:%S")
    return out.astype(object).where(out.notna(), None).to_dict(orient="records")


def search_filter(df: pd.DataFrame, q: str | None, column: str | None = None, value: str | None = None) -> pd.DataFrame:
    if df.empty:
        return df
    if column and value and column in df.columns:
        df = df[df[column].astype(str).str.lower() == value.lower()]
    if q:
        mask = df.astype(str).apply(lambda col: col.str.contains(q, case=False, na=False, regex=False)).any(axis=1)
        df = df[mask]
    return df


def export_bytes(df: pd.DataFrame, fmt: str) -> tuple[bytes, str, str]:
    if fmt == "xlsx":
        buf = io.BytesIO()
        out = df.copy()
        for c in out.columns:  # Excel cannot store tz-aware datetimes
            if pd.api.types.is_datetime64_any_dtype(out[c]):
                out[c] = out[c].dt.tz_localize(None)
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            out.to_excel(xw, index=False, sheet_name="data")
        return buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "xlsx"
    return df.to_csv(index=False).encode("utf-8"), "text/csv", "csv"
