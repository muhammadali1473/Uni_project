"""Shared data structures returned by every extractor."""
from dataclasses import dataclass, field


@dataclass
class PageText:
    number: int  # page (PDF/DOCX) or slide (PPTX) or sheet index
    text: str
    heading: str | None = None


@dataclass
class ExtractedDocument:
    pages: list[PageText] = field(default_factory=list)
    headings: list[dict] = field(default_factory=list)  # {"text":..., "page":..., "level":...}
    tables: list[dict] = field(default_factory=list)  # {"page":..., "rows": [[...]]}
    metadata: dict = field(default_factory=dict)
    used_ocr: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text.strip())
