"""Citation helpers: number each retrieved chunk [n] and build a source list for the client."""


def build_sources(hits: list[dict]) -> list[dict]:
    return [{
        "index": i, "type": "document", "chunk_id": h["chunk_id"], "document_id": h["document_id"],
        "filename": h["filename"], "page": h["page"], "heading": h.get("heading"),
        "score": h.get("rerank_score", h["score"]), "similarity": h["score"],
        "snippet": h["text"][:400], "snippet_full": h["text"], "for_question": h.get("for_question"),
    } for i, h in enumerate(hits, start=1)]


def build_web_sources(results: list[dict], start: int) -> list[dict]:
    return [{"index": start + i, "type": "web", "title": r["title"], "url": r["url"], "snippet": r["snippet"][:400],
             "snippet_full": r["snippet"]} for i, r in enumerate(results)]


def public(sources: list[dict]) -> list[dict]:
    """Strip the large prompt-only field before sending sources to the client / DB."""
    return [{k: v for k, v in s.items() if k != "snippet_full"} for s in sources]


def label(src: dict) -> str:
    if src["type"] == "web":
        return f"{src['title']} ({src['url']})"
    page = f", p.{src['page']}" if src.get("page") else ""
    return f"{src['filename']}{page}"
