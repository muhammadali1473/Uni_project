"""Text similarity: TF-IDF cosine, semantic (embedding) cosine and document comparison.

Cosine similarity is implemented by hand with NumPy (and cross-checked against scikit-learn in the tests).
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from app.data_science.preprocessing import preprocess_for_ml


def cosine_matrix(a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """Pairwise cosine similarity: (A·Bᵀ) / (‖A‖‖B‖), computed with NumPy."""
    b = a if b is None else b
    a_n = np.linalg.norm(a, axis=1, keepdims=True)
    b_n = np.linalg.norm(b, axis=1, keepdims=True)
    a_n[a_n == 0] = 1.0
    b_n[b_n == 0] = 1.0
    return (a / a_n) @ (b / b_n).T


def tfidf_similarity(texts: list[str]) -> dict:
    """TF-IDF vectors for each text and their pairwise cosine similarity."""
    if len(texts) < 2:
        raise ValueError("Need at least two texts to compare")
    cleaned = [preprocess_for_ml(t) for t in texts]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    X = vec.fit_transform(cleaned).toarray()
    return {
        "matrix": np.round(cosine_matrix(X), 4).tolist(),
        "vocabulary_size": int(X.shape[1]),
        "method": "TF-IDF (1-2 grams, sublinear tf) + cosine similarity",
    }


def semantic_similarity(texts: list[str]) -> dict:
    from app.services.embedding_service import get_embedding_service

    emb = get_embedding_service()
    vecs = emb.encode(texts)
    return {
        "matrix": np.round(cosine_matrix(vecs), 4).tolist(),
        "dimension": emb.dimension,
        "method": f"Sentence-Transformer embeddings ({emb.model_name}) + cosine similarity",
    }


def shared_terms(a: str, b: str, top_n: int = 10) -> list[str]:
    """Highest-weight TF-IDF terms the two texts have in common."""
    vec = TfidfVectorizer(sublinear_tf=True)
    X = vec.fit_transform([preprocess_for_ml(a), preprocess_for_ml(b)]).toarray()
    common = np.minimum(X[0], X[1])
    idx = np.argsort(common)[::-1][:top_n]
    terms = np.array(vec.get_feature_names_out())
    return [str(terms[i]) for i in idx if common[i] > 0]


def compare_texts(named_texts: dict[str, str], method: str = "both") -> dict:
    names = list(named_texts.keys())
    texts = list(named_texts.values())
    out: dict = {"names": names}
    if method in ("tfidf", "both"):
        out["tfidf"] = tfidf_similarity(texts)
    if method in ("semantic", "both"):
        out["semantic"] = semantic_similarity(texts)
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            p = {"a": names[i], "b": names[j], "shared_terms": shared_terms(texts[i], texts[j])}
            if "tfidf" in out:
                p["tfidf_cosine"] = out["tfidf"]["matrix"][i][j]
            if "semantic" in out:
                p["semantic_cosine"] = out["semantic"]["matrix"][i][j]
            pairs.append(p)
    out["pairs"] = pairs
    return out
