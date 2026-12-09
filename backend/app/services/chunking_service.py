"""Sentence-aware chunking with configurable size and overlap. Chunks never cross page boundaries,
so each chunk keeps an exact page/slide reference for citations."""
from dataclasses import dataclass

from app.core.config import get_settings
from app.data_science.preprocessing import clean_text, split_sentences
from app.services.document_types import PageText


@dataclass
class ChunkPiece:
    text: str
    page: int | None
    heading: str | None


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    sentences = split_sentences(text) or [text]
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for sent in sentences:
        # Hard-split any single sentence longer than the chunk size.
        while len(sent) > chunk_size:
            if current:
                chunks.append(" ".join(current))
                current, length = [], 0
            chunks.append(sent[:chunk_size])
            sent = sent[max(chunk_size - overlap, 1):]
        if length + len(sent) + 1 > chunk_size and current:
            chunks.append(" ".join(current))
            # carry trailing sentences forward as overlap
            carry: list[str] = []
            carried = 0
            for s in reversed(current):
                if carried + len(s) > overlap:
                    break
                carry.insert(0, s)
                carried += len(s) + 1
            current, length = carry, carried
        current.append(sent)
        length += len(sent) + 1
    if current:
        chunks.append(" ".join(current))
    return [c.strip() for c in chunks if len(c.strip()) > 0]


def chunk_pages(pages: list[PageText], chunk_size: int | None = None, overlap: int | None = None) -> list[ChunkPiece]:
    s = get_settings()
    size = chunk_size or s.chunk_size
    ov = s.chunk_overlap if overlap is None else overlap
    if ov >= size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    out: list[ChunkPiece] = []
    for page in pages:
        text = clean_text(page.text)
        if not text:
            continue
        for piece in chunk_text(text, size, ov):
            if len(piece) >= 20:  # drop fragments too short to embed meaningfully
                out.append(ChunkPiece(text=piece, page=page.number, heading=page.heading))
    return out
