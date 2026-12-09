"""PDF extraction with PyMuPDF: text, headings (font-size heuristic), tables, metadata, OCR fallback."""
import logging
from pathlib import Path

import fitz  # PyMuPDF

from app.services.document_types import ExtractedDocument, PageText
from app.services.ocr_service import ocr_available, ocr_image_bytes

logger = logging.getLogger(__name__)

MIN_TEXT_CHARS_PER_PAGE = 25  # below this a page is treated as scanned


def _page_headings(page: "fitz.Page", page_no: int) -> list[dict]:
    """Detect headings as short lines whose font size is clearly above the page's body size."""
    try:
        blocks = page.get_text("dict")["blocks"]
    except Exception:
        return []
    sizes: list[float] = []
    lines: list[tuple[str, float]] = []
    for b in blocks:
        for line in b.get("lines", []):
            spans = line.get("spans", [])
            txt = "".join(s["text"] for s in spans).strip()
            if not txt:
                continue
            size = max(s["size"] for s in spans)
            sizes.append(size)
            lines.append((txt, size))
    if not sizes:
        return []
    sizes_sorted = sorted(sizes)
    body = sizes_sorted[len(sizes_sorted) // 2]
    out = []
    for txt, size in lines:
        if size >= body * 1.2 and 2 < len(txt) < 120:
            level = 1 if size >= body * 1.6 else 2
            out.append({"text": txt, "page": page_no, "level": level})
    return out


def _page_tables(page: "fitz.Page", page_no: int) -> list[dict]:
    try:
        finder = page.find_tables()
    except Exception:
        return []
    out = []
    for t in getattr(finder, "tables", []):
        try:
            rows = [[("" if c is None else str(c)) for c in row] for row in t.extract()]
        except Exception:
            continue
        if rows and len(rows) > 1:
            out.append({"page": page_no, "rows": rows})
    return out


def extract_pdf(path: Path) -> ExtractedDocument:
    doc = fitz.open(str(path))
    result = ExtractedDocument()
    meta = doc.metadata or {}
    result.metadata = {
        "title": meta.get("title") or None,
        "author": meta.get("author") or None,
        "subject": meta.get("subject") or None,
        "creator": meta.get("creator") or None,
        "creation_date": meta.get("creationDate") or None,
        "page_count": doc.page_count,
    }
    ocr_pages = 0
    for i, page in enumerate(doc, start=1):
        text = page.get_text("text") or ""
        if len(text.strip()) < MIN_TEXT_CHARS_PER_PAGE:
            # Likely a scanned page: render it and OCR it.
            if ocr_available():
                try:
                    pix = page.get_pixmap(dpi=200)
                    text = ocr_image_bytes(pix.tobytes("png"))
                    ocr_pages += 1
                except Exception as exc:
                    result.warnings.append(f"OCR failed on page {i}: {exc}")
            else:
                result.warnings.append(f"Page {i} has no text layer and Tesseract OCR is not installed.")
        heads = _page_headings(page, i)
        result.headings.extend(heads)
        result.tables.extend(_page_tables(page, i))
        result.pages.append(PageText(number=i, text=text, heading=heads[0]["text"] if heads else None))
    doc.close()
    result.used_ocr = ocr_pages > 0
    result.metadata["ocr_pages"] = ocr_pages
    return result
