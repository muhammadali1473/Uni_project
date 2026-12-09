"""Context ranking: combine dense similarity with a lexical (keyword-overlap) signal, then diversify so
one document cannot monopolise the context in multi-document questions."""
from app.data_science.preprocessing import lemmatize, remove_stopwords, tokenize


def _terms(text: str) -> set[str]:
    return set(lemmatize(remove_stopwords(tokenize(text))))


def rerank(query: str, hits: list[dict], top_k: int, per_doc_cap: int | None = None,
           alpha: float = 0.8) -> list[dict]:
    """score = alpha * semantic + (1-alpha) * lexical_overlap. Adds `rerank_score` to each hit."""
    q = _terms(query)
    for h in hits:
        t = _terms(h["text"])
        lex = len(q & t) / len(q) if q else 0.0
        h["lexical"] = round(lex, 4)
        h["rerank_score"] = round(alpha * h["score"] + (1 - alpha) * lex, 4)
    ranked = sorted(hits, key=lambda h: h["rerank_score"], reverse=True)
    if not per_doc_cap:
        return ranked[:top_k]
    out, counts = [], {}
    for h in ranked:
        if counts.get(h["document_id"], 0) >= per_doc_cap:
            continue
        counts[h["document_id"]] = counts.get(h["document_id"], 0) + 1
        out.append(h)
        if len(out) >= top_k:
            break
    return out
