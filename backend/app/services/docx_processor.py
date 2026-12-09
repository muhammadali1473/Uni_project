"""DOCX extraction with python-docx: paragraphs, heading styles, tables, core properties.

DOCX has no fixed pagination, so "pages" are logical sections split at Heading 1/2 boundaries.
"""
from pathlib import Path

import docx

from app.services.document_types import ExtractedDocument, PageText


def extract_docx(path: Path) -> ExtractedDocument:
    d = docx.Document(str(path))
    result = ExtractedDocument()
    cp = d.core_properties
    result.metadata = {
        "title": cp.title or None,
        "author": cp.author or None,
        "subject": cp.subject or None,
        "creation_date": str(cp.created) if cp.created else None,
    }
    sections: list[tuple[str | None, list[str]]] = [(None, [])]
    for para in d.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name or "") if para.style is not None else ""
        if style.lower().startswith("heading") or style.lower() == "title":
            digits = "".join(ch for ch in style if ch.isdigit())
            level = int(digits) if digits else 1
            result.headings.append({"text": text, "page": len(sections), "level": level})
            if level <= 2:
                sections.append((text, []))
        sections[-1][1].append(text)
    for table in d.tables:
        rows = [[c.text.strip() for c in row.cells] for row in table.rows]
        if rows:
            result.tables.append({"page": len(sections), "rows": rows})
            sections[-1][1].append("\n".join(" | ".join(r) for r in rows))
    for i, (heading, lines) in enumerate((s for s in sections if s[1]), start=1):
        result.pages.append(PageText(number=i, text="\n".join(lines), heading=heading))
    return result
