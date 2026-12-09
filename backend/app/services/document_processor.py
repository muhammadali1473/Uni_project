"""Dispatcher: picks an extractor by extension, then chunks, embeds and indexes the result.

`process_document` is meant to run as a FastAPI background task and records progress in the DB.
"""
import json
import logging
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from app.database.connection import SessionLocal
from app.database.models import Chunk, Document
from app.services.chunking_service import chunk_pages
from app.services.docx_processor import extract_docx
from app.services.document_types import ExtractedDocument, PageText
from app.services.ocr_service import ocr_image_bytes
from app.services.pdf_processor import extract_pdf
from app.services.pptx_processor import extract_pptx
from app.services.spreadsheet_processor import extract_spreadsheet

logger = logging.getLogger(__name__)

TEXT_EXT = {"txt", "md", "markdown", "json", "rtf"}
IMAGE_EXT = {"png", "jpg", "jpeg", "tiff", "bmp"}


def _libreoffice() -> str | None:
    return shutil.which("soffice") or shutil.which("libreoffice")


def _convert_legacy(path: Path, target_ext: str) -> Path:
    """Convert legacy .doc/.ppt to docx/pptx with LibreOffice when available."""
    exe = _libreoffice()
    if not exe:
        raise RuntimeError(
            f"Legacy .{path.suffix.lstrip('.')} files need LibreOffice for conversion. "
            f"Save the file as .{target_ext} (or PDF) and upload again."
        )
    out_dir = Path(tempfile.mkdtemp())
    subprocess.run(
        [exe, "--headless", "--convert-to", target_ext, "--outdir", str(out_dir), str(path)],
        check=True, capture_output=True, timeout=120,
    )
    converted = out_dir / f"{path.stem}.{target_ext}"
    if not converted.exists():
        raise RuntimeError("LibreOffice conversion failed")
    return converted


def _extract_html(path: Path) -> ExtractedDocument:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    heads = [{"text": re.sub(r"<[^>]+>", "", m).strip(), "page": 1, "level": 1}
             for m in re.findall(r"(?is)<h[1-3][^>]*>(.*?)</h[1-3]>", raw)]
    text = re.sub(r"<[^>]+>", " ", raw)
    text = re.sub(r"[ \t]+", " ", text)
    return ExtractedDocument(pages=[PageText(1, text.strip())], headings=heads)


def _extract_text(path: Path) -> ExtractedDocument:
    text = path.read_text(encoding="utf-8", errors="ignore")
    ext = path.suffix.lower().lstrip(".")
    res = ExtractedDocument(pages=[PageText(1, text)])
    if ext in ("md", "markdown"):
        res.headings = [
            {"text": m.group(2).strip(), "page": 1, "level": len(m.group(1))}
            for m in re.finditer(r"^(#{1,4})\s+(.+)$", text, flags=re.M)
        ]
    elif ext == "json":
        try:
            json.loads(text)
            res.metadata["valid_json"] = True
        except Exception:
            res.metadata["valid_json"] = False
    return res


def extract(path: Path) -> ExtractedDocument:
    ext = path.suffix.lower().lstrip(".")
    if ext == "pdf":
        return extract_pdf(path)
    if ext == "pptx":
        return extract_pptx(path)
    if ext == "ppt":
        return extract_pptx(_convert_legacy(path, "pptx"))
    if ext == "docx":
        return extract_docx(path)
    if ext == "doc":
        return extract_docx(_convert_legacy(path, "docx"))
    if ext in ("csv", "xlsx", "xls"):
        return extract_spreadsheet(path)
    if ext in ("html", "htm"):
        return _extract_html(path)
    if ext in TEXT_EXT:
        return _extract_text(path)
    if ext in IMAGE_EXT:
        text = ocr_image_bytes(path.read_bytes())
        return ExtractedDocument(pages=[PageText(1, text)], used_ocr=True)
    raise ValueError(f"Unsupported file type: .{ext}")


def process_document(doc_id: str) -> None:
    """Extract → clean → chunk → embed → index. Updates Document.status/progress along the way."""
    from app.services.embedding_service import get_embedding_service
    from app.services.vector_store import get_vector_store

    db = SessionLocal()
    try:
        doc = db.get(Document, doc_id)
        if doc is None:
            return
        doc.status, doc.progress = "processing", 5
        db.commit()

        extracted = extract(Path(doc.stored_path))
        full_text = extracted.full_text
        if not full_text.strip():
            msg = "No text could be extracted."
            if extracted.warnings:
                msg += " " + " ".join(extracted.warnings[:2])
            raise ValueError(msg)
        doc.extracted_text = full_text
        doc.headings = extracted.headings[:500]
        doc.tables = extracted.tables[:50]
        doc.doc_metadata = {**extracted.metadata, "warnings": extracted.warnings[:10]}
        doc.page_count = len(extracted.pages)
        doc.word_count = len(full_text.split())
        doc.used_ocr = extracted.used_ocr
        doc.progress = 35
        db.commit()

        pieces = chunk_pages(extracted.pages)
        chunks = [
            Chunk(document_id=doc.id, chunk_index=i, text=p.text, page=p.page, heading=p.heading,
                  char_count=len(p.text), token_count=len(p.text.split()))
            for i, p in enumerate(pieces)
        ]
        db.add_all(chunks)
        db.flush()  # assigns chunk ids
        doc.progress = 55
        db.commit()

        embedder = get_embedding_service()
        vectors = embedder.encode([c.text for c in chunks])
        for c, v in zip(chunks, vectors):
            c.embedding = v.astype("float32").tobytes()
        doc.progress = 85
        db.commit()

        get_vector_store().add([c.id for c in chunks], vectors)
        doc.status, doc.progress = "processed", 100
        doc.processed_at = datetime.now(timezone.utc)
        db.commit()
    except Exception as exc:
        logger.exception("Processing failed for %s", doc_id)
        db.rollback()
        doc = db.get(Document, doc_id)
        if doc is not None:
            doc.status, doc.progress, doc.error = "failed", 100, str(exc)[:1000]
            db.commit()
    finally:
        db.close()
