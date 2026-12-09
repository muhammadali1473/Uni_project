"""PPTX extraction with python-pptx: slide text, titles as headings, tables, speaker notes."""
from pathlib import Path

from pptx import Presentation

from app.services.document_types import ExtractedDocument, PageText


def extract_pptx(path: Path) -> ExtractedDocument:
    prs = Presentation(str(path))
    result = ExtractedDocument()
    props = prs.core_properties
    result.metadata = {
        "title": props.title or None,
        "author": props.author or None,
        "subject": props.subject or None,
        "slide_count": len(prs.slides),
        "creation_date": str(props.created) if props.created else None,
    }
    for idx, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        title = None
        if slide.shapes.title is not None and slide.shapes.title.has_text_frame:
            title = slide.shapes.title.text_frame.text.strip() or None
        for shape in slide.shapes:
            if shape.has_text_frame:
                txt = shape.text_frame.text.strip()
                if txt:
                    parts.append(txt)
            if getattr(shape, "has_table", False) and shape.has_table:
                rows = [[cell.text.strip() for cell in row.cells] for row in shape.table.rows]
                if rows:
                    result.tables.append({"page": idx, "rows": rows})
                    parts.append("\n".join(" | ".join(r) for r in rows))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"[Speaker notes] {notes}")
        if title:
            result.headings.append({"text": title, "page": idx, "level": 1})
        result.pages.append(PageText(number=idx, text="\n".join(parts), heading=title))
    return result
